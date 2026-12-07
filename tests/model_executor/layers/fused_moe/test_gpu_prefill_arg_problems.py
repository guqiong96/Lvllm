# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A row the GPU-prefill tier is handed has to be numbers (no CUDA).

The cutlass combine adds ``weight * expert_output`` in fixed point and skips a
summand whose magnitude reaches 2**23 instead of saturating. The clamp in the
epilogue bounds the expert output but not the routing weight, so one non-finite
value reaches every summand of the row: the row is then the sum of nothing,
which is finite, so nothing downstream reports it. The count this side can name
is the one the guard prints as ``summand(s) ... were SKIPPED`` -- a whole step's
worth (rows x topk x hidden) is what an all-non-finite weight tensor produces.

Whether the value came in that way or was made in the tier is the difference
between a bug in the sliced forward and a bug in the engine, and only the
tensors at the hand-over point can say which, so this is checked before the call.
"""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.routed_experts import (
    gpu_prefill_arg_problems,
)

ROWS, HIDDEN, TOPK, EXPERTS = 8, 64, 6, 128


def args(rows: int = ROWS):
    torch.manual_seed(0)
    hidden = torch.randn(rows, HIDDEN, dtype=torch.bfloat16)
    weights = torch.rand(rows, TOPK, dtype=torch.float32) / TOPK
    ids = torch.randint(0, EXPERTS, (rows, TOPK), dtype=torch.int32)
    return hidden, weights, ids


def check(hidden, weights, ids):
    return gpu_prefill_arg_problems(hidden, weights, ids, TOPK)


def test_clean_args_are_not_a_problem():
    problems, detail = check(*args())
    assert problems == []
    # The record is what makes a served step readable: shapes and the slack the
    # storage leaves past each view.
    for name in ("hidden_states", "topk_ids", "topk_weights"):
        assert name in detail


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("which", ["hidden_states", "topk_weights"])
def test_a_non_finite_value_is_reported_with_its_row(which, bad):
    hidden, weights, ids = args()
    target = hidden if which == "hidden_states" else weights
    target[3, 1] = bad
    problems, _ = check(hidden, weights, ids)
    assert any(which in p and "row 3" in p for p in problems), problems


def test_the_same_bytes_without_the_nan_are_clean():
    """Not every check is a tautology: mutate one element and expect a verdict.

    Without this the report above could pass because it fires on everything.
    """
    hidden, weights, ids = args()
    before, _ = check(hidden, weights.clone(), ids)
    weights[0, 0] = float("nan")
    after, _ = check(hidden, weights, ids)
    assert before == []
    assert after


def test_a_routing_row_short_of_the_activations_is_a_problem():
    hidden, weights, ids = args()
    problems, _ = check(hidden, weights[:-1], ids)
    assert any("topk_weights" in p for p in problems), problems


def test_a_non_contiguous_activation_is_a_problem():
    hidden, weights, ids = args()
    problems, _ = check(hidden.t(), weights, ids)
    assert any("hidden_states" in p and "contiguous" in p for p in problems), problems
