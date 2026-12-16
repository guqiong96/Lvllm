# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whether each drafter's own decode batch finds a CUDA graph of its own shape.

A draft step that misses a graph pays its host launch time on every decode step,
so the shapes a drafter dispatches with and the shapes its manager declares are
compared here, without a GPU.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.v1.worker.gpu import cudagraph_utils as gpu_cudagraph_utils
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
    _is_compatible,
)
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    SpeculatorCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.config import EagleSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.config import (
    MultiModuleMTPSpeculatorConfig,
)

from .test_cudagraph_manager import _create_decode_vllm_config

pytestmark = pytest.mark.cpu_test

_REQUEST_SIZES = [1, 2, 4, 8]
_MAX_NUM_SEQS = 8
_CAPTURE_DEFAULTS = SimpleNamespace(
    max_prefill_tokens=None, max_decode_tokens=None, max_decode_requests=None
)


def _prepare_offline_cudagraphs(
    monkeypatch, request_sizes: list[int] = _REQUEST_SIZES
) -> None:
    """Cut the platform and process-group calls the capture plan does not need."""
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    platform = gpu_cudagraph_utils.current_platform
    monkeypatch.setattr(platform, "get_global_graph_pool", lambda: None)
    monkeypatch.setattr(
        platform, "get_cudagraph_capture_defaults", lambda config: _CAPTURE_DEFAULTS
    )
    monkeypatch.setattr(
        platform,
        "get_decode_cudagraph_capture_grid",
        lambda limit: [size for size in request_sizes if size <= limit],
    )


def _draft_decode_manager(
    monkeypatch, num_speculative_tokens: int, speculator_config
) -> tuple[CudaGraphManager, list[int]]:
    """The draft decode manager of an autoregressive speculator: one token per
    request, at the request counts `get_draft_decode_cudagraph_request_sizes`
    declares for it."""
    vllm_config = _create_decode_vllm_config(
        _REQUEST_SIZES,
        num_speculative_tokens=num_speculative_tokens,
        max_num_seqs=_MAX_NUM_SEQS,
        decode_sizes=_REQUEST_SIZES,
    )
    vllm_config.speculative_config = SimpleNamespace(
        speculator_config=speculator_config
    )
    sizes = VllmConfig.get_draft_decode_cudagraph_request_sizes(vllm_config)
    manager = SpeculatorCudaGraphManager(
        vllm_config,
        torch.device("cpu"),
        CUDAGraphMode.FULL_DECODE_ONLY,
        decode_query_lens={1: _MAX_NUM_SEQS},
        decode_request_sizes=sizes,
    )
    manager._graphs_captured = True
    return manager, sizes


def _draft_batch_desc(manager: CudaGraphManager, num_reqs: int):
    """The descriptor a draft step replays for `num_reqs` one-token queries."""
    desc, _ = dispatch_cg_and_sync_dp(
        manager,
        num_reqs,
        num_reqs,
        uniform_token_count=1,
        dp_size=1,
        dp_rank=0,
        parallel_config=manager.vllm_config.parallel_config,
    )
    return desc


def test_one_token_draft_decodes_replay_a_graph_of_their_own_shape(monkeypatch):
    """A drafter that drafts one token per request declares those shapes, so its
    draft step replays instead of launching every kernel of the step."""
    _prepare_offline_cudagraphs(monkeypatch)
    manager, sizes = _draft_decode_manager(
        monkeypatch, num_speculative_tokens=3, speculator_config=MTPSpeculatorConfig
    )

    assert sizes == _REQUEST_SIZES
    for num_reqs in (1, 2, 8):
        desc = _draft_batch_desc(manager, num_reqs)
        assert desc.cg_mode == CUDAGraphMode.FULL
        # Padded to a request count, never widened to the verifier's query length.
        assert desc.uniform_token_count == 1
        assert desc.num_tokens % num_reqs == 0


@pytest.mark.parametrize(
    "speculator_config", [MultiModuleMTPSpeculatorConfig, DSparkSpeculatorConfig]
)
def test_drafters_without_one_token_draft_decodes_declare_no_draft_graphs(
    monkeypatch, speculator_config
):
    """A drafter whose steps are not one token per request declares none of
    these graphs, so such a batch has nothing to replay."""
    _prepare_offline_cudagraphs(monkeypatch)
    manager, sizes = _draft_decode_manager(
        monkeypatch, num_speculative_tokens=3, speculator_config=speculator_config
    )

    assert not speculator_config.one_token_draft_decodes
    assert sizes == []
    assert _draft_batch_desc(manager, 1).cg_mode == CUDAGraphMode.NONE


def test_the_one_token_draft_decodes_flag_is_what_covers_the_draft_step(
    monkeypatch,
):
    """One flag apart: with it the same config replays, without it it is eager."""
    _prepare_offline_cudagraphs(monkeypatch)
    covered, _ = _draft_decode_manager(
        monkeypatch, num_speculative_tokens=3, speculator_config=EagleSpeculatorConfig
    )
    eager, _ = _draft_decode_manager(
        monkeypatch,
        num_speculative_tokens=3,
        speculator_config=SimpleNamespace(one_token_draft_decodes=False),
    )

    assert _draft_batch_desc(covered, 1).cg_mode == CUDAGraphMode.FULL
    assert _draft_batch_desc(eager, 1).cg_mode == CUDAGraphMode.NONE


@pytest.mark.parametrize(
    ("num_speculative_tokens", "expected"), [(1, []), (2, _REQUEST_SIZES)]
)
def test_draft_decode_graphs_need_more_than_one_draft_token(
    monkeypatch, num_speculative_tokens, expected
):
    """One draft token means no extra draft step to cover, so no one-token
    graphs are declared for it."""
    _prepare_offline_cudagraphs(monkeypatch)
    _, sizes = _draft_decode_manager(
        monkeypatch,
        num_speculative_tokens=num_speculative_tokens,
        speculator_config=MTPSpeculatorConfig,
    )

    assert sizes == expected


@pytest.mark.parametrize("num_speculative_tokens", [1, 3])
def test_a_wider_uniform_graph_never_serves_a_narrower_draft_batch(
    num_speculative_tokens,
):
    """A graph captured for `q` tokens per request is not compatible with a
    batch of another per-request count, so a draft step cannot be absorbed into
    the verifier's wider graph."""
    query_len = num_speculative_tokens + 1
    descs = [
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=num_reqs * query_len,
            num_reqs=num_reqs,
            uniform_token_count=query_len,
        )
        for num_reqs in _REQUEST_SIZES
    ]

    def matches(num_tokens: int, uniform_token_count: int) -> list[bool]:
        return [
            _is_compatible(
                desc,
                num_reqs=1,
                num_tokens=num_tokens,
                uniform_token_count=uniform_token_count,
                num_active_loras=0,
                max_query_len=None,
                num_ubatches=1,
            )
            for desc in descs
        ]

    assert not any(matches(1, 1))
    assert any(matches(query_len, query_len))


@pytest.mark.parametrize("declared_query_len", [1, 4])
def test_a_drafter_gets_a_graph_only_for_the_query_lengths_it_declares(
    monkeypatch, declared_query_len
):
    """Dispatch finds a FULL graph for a declared query length and no graph for
    one it does not declare, whatever drafter the length belongs to."""
    _prepare_offline_cudagraphs(monkeypatch)
    vllm_config = _create_decode_vllm_config(
        _REQUEST_SIZES,
        num_speculative_tokens=3,
        max_num_seqs=_MAX_NUM_SEQS,
        decode_sizes=_REQUEST_SIZES,
    )
    manager = CudaGraphManager(
        vllm_config,
        torch.device("cpu"),
        CUDAGraphMode.FULL_DECODE_ONLY,
        decode_query_lens={declared_query_len: _MAX_NUM_SEQS},
    )
    manager._graphs_captured = True

    def dispatch(tokens: int, uniform_token_count: int):
        desc, _ = dispatch_cg_and_sync_dp(
            manager,
            1,
            tokens,
            uniform_token_count=uniform_token_count,
            dp_size=1,
            dp_rank=0,
            parallel_config=vllm_config.parallel_config,
        )
        return desc

    assert dispatch(declared_query_len, declared_query_len).cg_mode == (
        CUDAGraphMode.FULL
    )
    undeclared = declared_query_len + 1
    assert dispatch(undeclared, undeclared).cg_mode == CUDAGraphMode.NONE


def _draft_prefill_manager(
    monkeypatch, cudagraph_mode: CUDAGraphMode, num_speculative_tokens: int = 3
) -> CudaGraphManager:
    """The manager of the draft's first step, built the way the target-dependent
    drafter builds it: at the target's own decode query length."""
    _prepare_offline_cudagraphs(monkeypatch)
    vllm_config = _create_decode_vllm_config(
        _REQUEST_SIZES,
        num_speculative_tokens=num_speculative_tokens,
        max_num_seqs=_MAX_NUM_SEQS,
        decode_sizes=_REQUEST_SIZES,
    )
    return SpeculatorCudaGraphManager(
        vllm_config,
        torch.device("cpu"),
        cudagraph_mode,
        VllmConfig.get_decode_cudagraph_query_lens(
            vllm_config, vllm_config.uniform_decode_query_len
        ),
    )


@pytest.mark.parametrize(
    ("cudagraph_mode", "expects_prefill_graphs"),
    [
        (CUDAGraphMode.FULL_DECODE_ONLY, False),
        (CUDAGraphMode.FULL_AND_PIECEWISE, True),
    ],
)
def test_turning_prefill_graphs_off_leaves_only_decode_shapes(
    monkeypatch, cudagraph_mode, expects_prefill_graphs
):
    """With prefill graphs off the draft's first-step manager holds nothing but
    decode shapes, so capturing what it holds cannot capture a wide prefill;
    with prefill graphs on it does hold them, which is the case the gate guards."""
    manager = _draft_prefill_manager(monkeypatch, cudagraph_mode)

    assert bool(CUDAGraphMode.PIECEWISE in manager._capture_descs) is (
        expects_prefill_graphs
    )
    if not expects_prefill_graphs:
        assert manager.needs_capture()
        assert all(
            desc.uniform_token_count == 4
            for desc in manager._capture_descs[CUDAGraphMode.FULL]
        )


@pytest.mark.parametrize(
    ("cudagraph_mode", "expected"),
    [
        (CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL),
        (CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.FULL),
        (CUDAGraphMode.NONE, CUDAGraphMode.NONE),
    ],
)
def test_the_first_draft_step_shape_is_a_declared_decode_shape(
    monkeypatch, cudagraph_mode, expected
):
    """The draft's first step carries the verified tokens, one query per draft
    position: the shape its manager declares, so only the gate keeps it off the
    graphs."""
    manager = _draft_prefill_manager(monkeypatch, cudagraph_mode)
    manager._graphs_captured = True
    query_len = manager.decode_query_len

    desc, _ = dispatch_cg_and_sync_dp(
        manager,
        1,
        query_len,
        uniform_token_count=query_len,
        max_query_len=query_len,
        dp_size=1,
        dp_rank=0,
        parallel_config=manager.vllm_config.parallel_config,
    )

    assert desc.cg_mode == expected


def test_a_graph_too_small_for_the_batch_is_not_a_candidate(monkeypatch):
    """The shape match above cannot pass on a graph the batch does not fit."""
    _prepare_offline_cudagraphs(monkeypatch)
    manager, sizes = _draft_decode_manager(
        monkeypatch, num_speculative_tokens=3, speculator_config=MTPSpeculatorConfig
    )
    assert sizes == _REQUEST_SIZES
    smallest = min(
        desc.num_tokens for desc in manager._capture_descs[CUDAGraphMode.FULL]
    )

    def fits(num_tokens: int) -> bool:
        return _is_compatible(
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL,
                num_tokens=num_tokens,
                num_reqs=max(num_tokens, 1),
                uniform_token_count=1,
            ),
            num_reqs=smallest,
            num_tokens=smallest,
            uniform_token_count=1,
            num_active_loras=0,
            max_query_len=None,
            num_ubatches=1,
        )

    assert fits(smallest)
    assert not fits(smallest - 1)
