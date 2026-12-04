# SPDX-License-Identifier: Apache-2.0
"""A token-axis gather writes into the stream buffer it was given, not a new one.

A 135k-token prompt on the 164k tier OOM'd inside the MTP draft's prefill. The
line the traceback named (`mtp.py`'s `fc_hidden`) was a
`ColumnParallelLinear(gather_output=True)`, which allocates its gathered output
on every forward, so the peak followed the row count: 626.00 MiB wanted against
475.44 MiB free. Reserving a second hc-wide buffer for it is not the fix either:
that costs 0.81 GiB of the 2.75 GiB KV pool and the tier will not boot at 164k
(estimated max length 102400). The draft already owns that geometry, so the
gather has to write there.

The width and the shape are the ones the engine runs with:
`get_forward_token_width(inner)` is the width the scheduler admits
(`LK_GPU_PREFILL_SUB_M` here) and the stream is the HC stream the draft gathers,
`hc_count x hidden_size` per token.

* the claim: gathering into the stream buffer adds nothing and returns it.
* the control: the allocating path, same width, must still measure the bytes.
* the destination: it is written, never read -- NaN in it must not survive.
* the geometry and the completeness: wrong shapes and unhomed gathers raise.
"""

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.utils.system_utils import update_environment_variables

mp.set_start_method("spawn", force=True)

# The draft gathers its HC stream: [T, hc_count, hidden_size] (the checkpoint
# config's hc_count and hidden_size).
HC_COUNT = 4
HIDDEN_SIZE = 2560
# Allocator bookkeeping, not a token-axis allocation.
MARGIN_MIB = 2
INNER = 1024
SUB_M = 32768


def _stream_bytes(rows: int) -> int:
    return rows * HC_COUNT * HIDDEN_SIZE * 2


def _worker(env: dict[str, str], case: str) -> None:
    update_environment_variables(env)
    torch.cuda.set_device(int(env["LOCAL_RANK"]))
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (init_distributed_environment,
                                  initialize_model_parallel)
    # initialize_model_parallel reads the config, so the context has to be open
    # before it, not only around the layer.
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=int(env["WORLD_SIZE"]), rank=int(env["RANK"]),
            distributed_init_method=f"tcp://{env['MASTER_ADDR']}:{env['MASTER_PORT']}",
            local_rank=int(env["LOCAL_RANK"]), backend="nccl")
        initialize_model_parallel(tensor_model_parallel_size=int(env["WORLD_SIZE"]))
        try:
            from vllm.utils.lk_moe_env import get_forward_token_width

            device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
            width = get_forward_token_width(INNER)
            assert width == SUB_M, (
                f"the engine's one forward width is {width}, this case assumes "
                f"{SUB_M}: keep the test and the engine on the same number")

            if case == "into-stream":
                _case_into_stream(env, device, width)
            elif case == "homeless":
                _case_homeless(env, device, width)
            elif case == "oversized":
                _case_oversized(device, width)
            elif case == "wrong-destination":
                _case_wrong_destination(device)
            elif case == "bad-geometry":
                _case_bad_geometry(device)
            else:
                _case_unhomed(device)
        finally:
            dist.destroy_process_group()


def _projection(device: torch.device):
    """The draft's `fc_hidden`: a shared HC projection, TP-sharded on columns."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.linear import ColumnParallelLinear

    with set_current_vllm_config(VllmConfig()):
        layer = ColumnParallelLinear(
            HIDDEN_SIZE, HIDDEN_SIZE, bias=False, return_bias=False
        ).to(device=device, dtype=torch.bfloat16)
    layer.weight.data.normal_(0, 0.02)
    return layer


def _peak_growth(fn) -> tuple[float, torch.Tensor]:
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20, out


def _reference_stream(stream: torch.Tensor, tp: int) -> torch.Tensor:
    """What the engine gathered before: NCCL's copies, concatenated."""
    from vllm.distributed import tensor_model_parallel_all_gather

    return tensor_model_parallel_all_gather(stream)


def _gather_home(device: torch.device, name: str = "test.fc_hidden",
                 shard_cols: int | None = None):
    from vllm.utils.lk_gather_home import GatherHome

    return GatherHome(
        name,
        (HC_COUNT, HIDDEN_SIZE),
        HIDDEN_SIZE // 2 if shard_cols is None else shard_cols,
        INNER,
        torch.bfloat16,
        device,
    )


def _case_into_stream(env: dict[str, str], device: torch.device,
                      width: int) -> None:
    tp = int(env["WORLD_SIZE"])
    layer = _projection(device)
    x = torch.randn(width, HC_COUNT, HIDDEN_SIZE, device=device,
                    dtype=torch.bfloat16)
    layer(x[:64])                        # lazy init stays out of the peak
    home = _gather_home(device, shard_cols=layer.output_size_per_partition)
    # The caller's stream buffer, as the draft's caller hands one over: NaN so a
    # byte the gather failed to write is visible rather than merely stale.
    stream = torch.full((width, HC_COUNT, HIDDEN_SIZE), float("nan"),
                        device=device, dtype=torch.bfloat16)
    gathered, out = _peak_growth(lambda: home.gather(stream, layer(x)))
    want = _reference_stream(layer(x), tp)

    assert out.data_ptr() == stream.data_ptr() and out.shape == stream.shape, (
        "the gathered stream is not the buffer the caller handed over")
    assert torch.equal(out, want), (
        "the gathered HC stream does not match the all-gather it replaces")
    assert not bool(torch.isnan(out).any()), (
        "the gather left unread bytes of the destination behind")
    if int(env["RANK"]) == 0:
        print(f"[gather-home] rows={width} growth={gathered:.1f} MiB "
              f"stream={_stream_bytes(width) / 2**20:.1f} MiB", flush=True)
    # Only the GEMM's own shard, half the gathered width at TP2, may still be
    # allocated per forward; anything more is the stream being re-allocated.
    shard_mib = _stream_bytes(width) // tp / 2**20
    assert gathered <= shard_mib + MARGIN_MIB, (
        f"gathering {width} rows added {gathered:.1f} MiB against a "
        f"{shard_mib:.1f} MiB shard: the {_stream_bytes(width) / 2**20:.1f} MiB "
        f"stream must be written into the caller's buffer, not allocated")


def _case_homeless(env: dict[str, str], device: torch.device,
                   width: int) -> None:
    tp = int(env["WORLD_SIZE"])
    layer = _projection(device)
    x = torch.randn(width, HC_COUNT, HIDDEN_SIZE, device=device,
                    dtype=torch.bfloat16)
    layer(x[:64])
    shard = layer(x)
    growth, out = _peak_growth(lambda: _reference_stream(shard, tp))
    assert tuple(out.shape) == (width, HC_COUNT, HIDDEN_SIZE), (
        f"the control gathered {tuple(out.shape)}, not the stream the claim case "
        f"gathers: the two are not measuring the same bytes")
    if int(env["RANK"]) == 0:
        print(f"[gather-home] rows={width} growth={growth:.1f} MiB "
              f"stream={_stream_bytes(width) / 2**20:.1f} MiB (allocating path)",
              flush=True)
    assert growth >= 0.8 * _stream_bytes(width) / 2**20, (
        f"gathering {width} rows the allocating way grew the peak by only "
        f"{growth:.1f} MiB against a {_stream_bytes(width) / 2**20:.1f} MiB "
        f"stream: the measurement cannot see a homeless gather, so a quiet "
        f"claim means nothing")


def _case_oversized(device: torch.device, width: int) -> None:
    home = _gather_home(device, "test.oversized")
    rows = width + 64
    stream = torch.empty(rows, HC_COUNT, HIDDEN_SIZE, device=device,
                         dtype=torch.bfloat16)
    shard = torch.randn(rows, HC_COUNT, HIDDEN_SIZE // 2, device=device,
                        dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="forward width"):
        home.gather(stream, shard)


def _case_wrong_destination(device: torch.device) -> None:
    home = _gather_home(device, "test.wrong_destination")
    rows = 256
    shard = torch.randn(rows, HC_COUNT, HIDDEN_SIZE // 2, device=device,
                        dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="stream destination"):
        home.gather(torch.empty(rows, HIDDEN_SIZE, device=device,
                                dtype=torch.bfloat16), shard)
    collapsed = torch.empty(rows * HC_COUNT, HIDDEN_SIZE, device=device,
                            dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="stream destination"):
        home.gather(collapsed, shard)


def _case_bad_geometry(device: torch.device) -> None:
    from vllm.utils.lk_gather_home import GatherHome

    with pytest.raises(RuntimeError, match="cannot build"):
        GatherHome("test.bad_geometry", (HC_COUNT, HIDDEN_SIZE),
                   HIDDEN_SIZE // 2 + 1, INNER, torch.bfloat16, device)
    with pytest.raises(RuntimeError, match="cannot build"):
        GatherHome("test.zero_geometry", (HC_COUNT, 0), 0, INNER,
                   torch.bfloat16, device)


def _case_unhomed(device: torch.device) -> None:
    from torch import nn

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.utils.lk_gather_home import unhomed_gathers

    class Homed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            with set_current_vllm_config(VllmConfig()):
                self.fc = ColumnParallelLinear(HIDDEN_SIZE, HIDDEN_SIZE)

    class Homeless(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            with set_current_vllm_config(VllmConfig()):
                self.fc = ColumnParallelLinear(HIDDEN_SIZE, HIDDEN_SIZE,
                                               gather_output=True)

    assert unhomed_gathers(Homed()) == [], (
        "a gather with no output allocation was reported as homeless")
    reported = unhomed_gathers(Homeless())
    assert reported == ["fc"], (
        f"a token-axis gather with no home must report itself, got {reported}")


def _run(case: str) -> None:
    procs = []
    port = {"into-stream": "23521", "homeless": "23522", "oversized": "23523",
            "wrong-destination": "23524", "unhomed": "23525",
            "bad-geometry": "23526"}[case]
    for rank in range(2):
        env = {
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
            "WORLD_SIZE": "2",
            "LOCAL_WORLD_SIZE": "2",
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": port,
            # The one width comes from the tier's own knob, and it exists only
            # while the GPU-prefill tier is on.
            "LK_MOE_HYBRID_ENABLED": "1",
            "LK_GPU_PREFILL_MIN_TOKENS": "1024",
            "LK_GPU_PREFILL_SUB_M": str(SUB_M),
        }
        proc = mp.Process(target=_worker, args=(env, case))
        procs.append(proc)
        proc.start()
    for proc in procs:
        proc.join()
    assert all(p.exitcode == 0 for p in procs), f"a rank failed the {case} case"


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                    reason="needs two GPUs to run a TP2 draft gather")
def test_the_draft_gather_writes_into_the_stream_buffer_it_was_given():
    _run("into-stream")


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                    reason="needs two GPUs to run a TP2 draft gather")
def test_the_measurement_sees_a_homeless_gather():
    # Control for the case above: the allocating path must still measure bytes.
    _run("homeless")


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                    reason="needs two GPUs to run a TP2 draft gather")
def test_more_rows_than_the_forward_admits_is_an_error_not_an_allocation():
    _run("oversized")


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                    reason="needs a TP group to build a column-parallel linear")
def test_a_stream_buffer_of_the_wrong_geometry_is_refused():
    _run("wrong-destination")


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                    reason="needs a TP group to build a column-parallel linear")
def test_a_shard_that_cannot_build_the_gathered_axis_is_refused():
    _run("bad-geometry")


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                    reason="needs a TP group to build a column-parallel linear")
def test_a_gather_with_no_home_reports_itself():
    _run("unhomed")
