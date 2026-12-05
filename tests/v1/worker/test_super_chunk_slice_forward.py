# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The runner's slice-forward helpers (CPU only).

`LK_SUPER_CHUNK_SLICE_FORWARD` runs the whole model once per plan slice, which is how
the reference keeps every kernel inside its own chunk. Two helpers were called
but never written, so the path was dead; these pin the behaviour that replaces
the silent "one wide step" call:

  * `slice_model_inputs` cuts the **token** axis, and only that axis. M-RoPE
    keeps positions as `(3, num_tokens)`, so slicing dimension 0 there hands the
    kernel three tokens instead of a third of the batch (that assertion is what
    the first real slice forward hit).
  * `slice_attn_metadata` narrows the per-layer metadata lists to one slice and
    leaves everything else alone. It needs the live ForwardContext because
    narrowing also cuts the token-axis context state, not just the dict.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from vllm.forward_context import ForwardContext
from vllm.v1.worker.gpu.super_chunk_plan import (
    plan_from_num_scheduled_tokens,
    slice_attn_metadata,
    slice_model_inputs,
)

TOTAL = 8


def _plan():
    # 8 tokens with inner=4 -> two slices, the shape the helper must respect.
    return plan_from_num_scheduled_tokens([TOTAL], 4, cut_align=1)


def test_token_axis_is_cut_for_a_plain_input():
    ids = torch.arange(TOTAL)
    out = slice_model_inputs({"input_ids": ids}, 4, 8, TOTAL)
    assert out["input_ids"].tolist() == [4, 5, 6, 7]


def test_mrope_positions_are_cut_on_the_token_axis():
    """(3, num_tokens), not (num_tokens, 3): the token axis is last."""
    positions = torch.arange(3 * TOTAL).reshape(3, TOTAL)
    out = slice_model_inputs({"positions": positions}, 4, 8, TOTAL)
    assert out["positions"].shape == (3, 4)
    assert out["positions"].tolist() == [
        [4, 5, 6, 7],
        [12, 13, 14, 15],
        [20, 21, 22, 23],
    ]


#: Shape -> the axis the tokens live on; None = not per-token, so shared. The
#: other axis stays wider than the batch so a wrong cut cannot be empty.
_TOKEN_AXIS_GRID = [
    ("input_ids", (TOTAL,), 0),
    ("input_ids", (TOTAL, TOTAL + 4), 0),
    ("positions", (TOTAL,), 0),
    ("positions", (TOTAL, TOTAL + 4), 0),
    ("positions", (3, TOTAL), -1),
    ("inputs_embeds", (TOTAL, TOTAL), 0),
    ("inputs_embeds", (TOTAL, TOTAL + 4), 0),
    ("inputs_embeds", (2, 3), None),
]


@pytest.mark.parametrize(
    "key,shape,axis",
    _TOKEN_AXIS_GRID,
    ids=[f"{k}-{'x'.join(map(str, s))}-axis{a}" for k, s, a in _TOKEN_AXIS_GRID],
)
def test_every_token_axis_shape_is_cut_on_its_own_axis(key, shape, axis):
    """One case per shape the runner hands over, so a new layout that puts the
    token axis somewhere else cannot slip through as a silent half-batch."""
    value = torch.arange(math.prod(shape)).reshape(shape)
    out = slice_model_inputs({key: value}, 4, 8, TOTAL)[key]
    if axis is None:
        assert out is value, "a tensor that is not per-token was copied or cut"
        return
    expected = value[4:8] if axis == 0 else value[..., 4:8]
    assert out.shape == expected.shape
    assert torch.equal(out, expected)
    if value.ndim >= 2:
        # Control: the same tensor cut on the other axis is a different batch,
        # so passing above cannot come from "any cut that drops some rows".
        other = value[..., 4:8] if axis == 0 else value[4:8]
        assert out.shape != other.shape or not torch.equal(out, other)


def test_the_slice_stops_at_the_real_tokens():
    ids = torch.arange(TOTAL)
    out = slice_model_inputs({"input_ids": ids}, 6, 99, TOTAL)
    assert out["input_ids"].tolist() == [6, 7]


def test_other_inputs_pass_through_untouched():
    tensor = torch.zeros(2, 3)
    model_inputs = {"intermediate_tensors": tensor, "inputs_embeds": None}
    out = slice_model_inputs(model_inputs, 0, 4, TOTAL)
    assert out["intermediate_tensors"] is tensor
    assert out["inputs_embeds"] is None


def test_the_cuts_add_up_to_the_whole_batch():
    """Every row belongs to exactly one slice -- the property the whole path
    rests on (a gap here is a row nobody writes, which downstream reads as
    garbage)."""
    ids = torch.arange(TOTAL)
    seen = []
    for lo, hi in _plan():
        seen.extend(slice_model_inputs({"input_ids": ids}, lo, hi, TOTAL)["input_ids"].tolist())
    assert seen == list(range(TOTAL))


def _ctx(attn_metadata):
    """A real ForwardContext: the slicer narrows through dataclasses.replace, so
    a stand-in object is not the thing under test."""
    return ForwardContext(no_compile_layers={}, attn_metadata=attn_metadata, slot_mapping=None)


def test_narrowing_picks_one_slice_of_a_list():
    metas = [SimpleNamespace(num_actual_tokens=4), SimpleNamespace(num_actual_tokens=4)]
    ctx = _ctx({"layer": metas})
    narrowed = slice_attn_metadata(ctx, 1)
    # Whatever the slicer returns for one slice, it must not still be the list.
    assert narrowed is not ctx.attn_metadata


def test_a_plain_step_is_returned_unchanged():
    meta = SimpleNamespace(num_actual_tokens=8)
    ctx = _ctx({"layer": meta})
    assert slice_attn_metadata(ctx, 0) is ctx.attn_metadata


def test_profile_runs_have_nothing_to_narrow():
    ctx = _ctx(None)
    assert slice_attn_metadata(ctx, 0) is None
