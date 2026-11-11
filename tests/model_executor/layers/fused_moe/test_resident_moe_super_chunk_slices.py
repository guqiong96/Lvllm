# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resident MoE on a super-chunk-wide forward (no CUDA, no model).

A super-chunk step hands the MoE the whole SUB_M batch while the inner chunk
stays small. The modular kernel sizes its scratch from the batch it is given
(``modular_kernel.py``: ``M = a1.size(1)``), so one wide call allocates a
SUB_M-wide workspace on every MoE layer: measured 2026-11-11 on qwen3.6
2x5060Ti, four 288 MiB workspaces (32768 x topk 8 x moe_inter 576 x bf16) plus
hidden-sized scratch, 4.16 GiB of the 5.86 GiB profile peak.

``_run_resident_moe`` walks the batch in inner-sized slices instead. That is
only legal because a MoE layer is a per-token function, so the tests below
check both the bookkeeping and the assumption: the last one repeats with a
per-slice callable that *does* mix rows and requires the answers to differ,
otherwise "sliced equals one-shot" would prove nothing.
"""

import torch

from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
    _run_resident_moe_impl,
)

INNER = 4
ROWS = 3 * INNER + 3  # 15: three full slices and a remainder


class Fake:
    """Only the attribute the helper reads."""

    class routed_experts:
        moe_batch_size = INNER


def run(runner, width=ROWS, mix_rows=False, ret=None):
    calls = []

    def run_fn(x, **kwargs):
        calls.append((x.shape[0], tuple(sorted(kwargs))))
        out = x * 2.0 if not mix_rows else x * 2.0 - x.float().mean(0, keepdim=True)
        return ret if ret is not None else out

    hidden = torch.arange(width, dtype=torch.float32).unsqueeze(1)
    betas = torch.arange(width, dtype=torch.float32).unsqueeze(1)  # per-row kwarg
    out = _run_resident_moe_impl(runner, run_fn, hidden, betas=betas)
    return out, calls, hidden


def test_wide_forward_is_walked_in_inner_slices():
    out, calls, hidden = run(Fake())
    assert calls == [(INNER, ("betas",))] * 3 + [(3, ("betas",))], calls
    assert torch.equal(out, hidden * 2.0)

    # Controls: exactly INNER rows, and fewer, must stay a single call.
    _, one, _ = run(Fake(), width=INNER)
    assert one == [(INNER, ("betas",))], one
    _, small, _ = run(Fake(), width=1)
    assert small == [(1, ("betas",))], small


def test_slicing_is_legal_only_because_the_layer_is_per_token():
    """The control test_wide_forward_is_walked_in_inner_slices needs."""
    mixed, calls, _ = run(Fake(), mix_rows=True)
    assert calls == [(INNER, ("betas",))] * 3 + [(3, ("betas",))], calls
    # A per-slice callable that mixes rows cannot reproduce the one-shot answer.
    x = torch.arange(ROWS, dtype=torch.float32).unsqueeze(1)
    one_shot = x * 2.0 - x.float().mean(0, keepdim=True)
    assert not torch.equal(mixed, one_shot)


def test_deferred_output_is_refused_instead_of_concatenated():
    try:
        run(Fake(), ret=object())
    except TypeError as exc:
        assert "deferred finalize" in str(exc), exc
    else:
        raise AssertionError("a non-tensor MoE output was concatenated")
