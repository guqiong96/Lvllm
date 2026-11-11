# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""B12x MoE on a super-chunk-wide forward (no CUDA, no model).

A super-chunk step hands every layer the whole SUB_M batch while the inner chunk
(``--max-num-batched-tokens``) stays small, but B12xMoEWrapper pre-slices its
output and workspace at ``FusedMoEConfig.max_num_tokens`` = the inner chunk and
raises above it. Measured 2026-11-11 on qwen3.6 2x5060 Ti, during the profile
run: "num_tokens (32768) exceeds max_num_tokens (4096)".

apply() now walks the batch in wrapper-width slices. That is only legal because
the kernel is a per-row function: routing is computed outside it, the FP4 scales
are static tensors, and nothing is reduced across tokens. Test 3 checks exactly
that assumption and not just the bookkeeping -- it repeats the whole thing with a
wrapper that *does* mix rows and requires the sliced answer to differ, otherwise
the equivalence asserted in test 1 would be a tautology.
"""

import inspect
import torch
from types import SimpleNamespace

from vllm.model_executor.layers.fused_moe.experts.flashinfer_b12x_moe import (
    FlashInferB12xExperts,
)

CAP = 4  # the wrapper width, i.e. the inner chunk
HIDDEN = 3
EXPERTS, TOPK = 4, 2


class FakeWrapper:
    """Stands in for B12xMoEWrapper: records widths, computes per row."""

    def __init__(self, mix_rows=False):
        self.widths = []
        self.mix_rows = mix_rows

    def run(self, *, x, token_selected_experts, token_final_scales, **_ignored):
        self.widths.append(x.shape[0])
        out = x.float() * 2.0 + token_selected_experts.sum(1, keepdim=True).float()
        out = out * token_final_scales.sum(1, keepdim=True).float()
        if self.mix_rows:
            out = out - out.mean(0, keepdim=True)
        return out.to(x.dtype)


def make(mix_rows=False):
    self = object.__new__(FlashInferB12xExperts)
    self.max_num_tokens = CAP
    # The scale attributes are read-only properties that forward to
    # quant_config, so they are set there, not on the instance.
    self.quant_config = SimpleNamespace(
        w1_scale=torch.ones(1),
        w2_scale=torch.ones(1),
        g1_alphas=torch.ones(EXPERTS),
        g2_alphas=torch.ones(EXPERTS),
    )
    self.w1_sf_mma = self.w2_sf_mma = torch.ones(EXPERTS)
    self._fc2_input_scale = torch.ones(1)
    self._wrapper = FakeWrapper(mix_rows=mix_rows)
    self._ensure_wrapper = lambda: None
    return self


def run(self, n):
    hidden = torch.arange(n * HIDDEN, dtype=torch.float32).reshape(n, HIDDEN)
    ids = torch.arange(n * TOPK).reshape(n, TOPK) % EXPERTS
    weights = (torch.arange(n * TOPK).reshape(n, TOPK) % 7 + 1) / 8.0
    output = torch.zeros(n, HIDDEN, dtype=torch.float32)
    # Everything after topk_ids (activation, global_num_experts, expert_map,
    # scales, workspaces, token meta) is unused by this experts class: apply()
    # takes its settings from self.
    unused = [None] * (
        len(inspect.signature(FlashInferB12xExperts.apply).parameters) - 8
    )
    FlashInferB12xExperts.apply(
        self,
        output,
        hidden,
        torch.zeros(1),
        torch.zeros(1),
        weights,
        ids,
        *unused,
        apply_router_weight_on_input=False,
    )
    return output


def one_shot(self, n):
    """One wrapper call over the whole batch, i.e. what apply() would do if
    the wrapper accepted the width."""
    hidden = torch.arange(n * HIDDEN, dtype=torch.float32).reshape(n, HIDDEN)
    ids = torch.arange(n * TOPK).reshape(n, TOPK) % EXPERTS
    weights = (torch.arange(n * TOPK).reshape(n, TOPK) % 7 + 1) / 8.0
    return self._run_wrapper(
        self._wrapper, hidden, torch.zeros(1), torch.zeros(1), ids, weights
    )


def test_a_wide_forward_is_walked_in_wrapper_width_slices():
    n = 3 * CAP + 3
    self = make()
    out = run(self, n)
    wrapper = self._wrapper
    assert wrapper.widths == [CAP, CAP, CAP, 3], wrapper.widths

    # Control: the same helper must not slice a forward the wrapper already
    # covers, and must not slice a plain step either.
    exact = make()
    run(exact, CAP)
    assert exact._wrapper.widths == [CAP], exact._wrapper.widths
    narrow = make()
    run(narrow, 1)
    assert narrow._wrapper.widths == [1], narrow._wrapper.widths

    # And the sliced answer is the one-shot answer over the whole batch,
    # row for row. apply() always slices a wide forward, so the one-shot
    # reference has to go through the wrapper directly.
    assert torch.equal(one_shot(make(), n), out)


def test_slicing_would_be_wrong_for_a_kernel_that_mixes_rows():
    """The control the test above needs: prove it can fail."""
    n = 3 * CAP + 3
    mixed = make(mix_rows=True)
    sliced = run(mixed, n)
    assert mixed._wrapper.widths == [CAP, CAP, CAP, 3]
    assert not torch.equal(one_shot(make(mix_rows=True), n), sliced)
