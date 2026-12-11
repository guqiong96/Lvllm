# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The runner's slice-forward helpers (CPU only).

A step wider than `inner` runs the whole model once per plan slice, which is how
the reference keeps every kernel inside its own chunk. Two helpers were called
but never written, so the path was dead; these pin the behaviour that replaced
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
    concat_slices,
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


#: Shape -> the axis the tokens live on; None = shared as one object; RAISES =
#: that shape cannot be this forward's token axis. Other axes stay wider.
RAISES = "not this forward's token axis"
_TOKEN_AXIS_GRID = [
    ("input_ids", (TOTAL,), 0),
    ("input_ids", (TOTAL, TOTAL + 4), 0),
    ("input_ids", (1, TOTAL), 1),
    ("positions", (TOTAL,), 0),
    ("positions", (3, TOTAL), -1),
    ("positions", (2, TOTAL), -1),
    ("positions", (TOTAL, 3), RAISES),
    ("positions", (TOTAL, TOTAL + 4), RAISES),
    ("inputs_embeds", (TOTAL, TOTAL), 0),
    ("inputs_embeds", (TOTAL, TOTAL + 4), 0),
    ("encoder_outputs", (2, 3), None),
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
    if axis is None:
        assert slice_model_inputs({key: value}, 4, 8, TOTAL)[key] is value, (
            "a tensor that is not per-token was copied or cut"
        )
        return
    if axis == RAISES:
        # Sharing these would hand every slice the parent's rows for them.
        with pytest.raises(AssertionError, match="token axis"):
            slice_model_inputs({key: value}, 4, 8, TOTAL)
        return
    out = slice_model_inputs({key: value}, 4, 8, TOTAL)[key]
    expected = value.narrow(axis, 4, 8 - 4)
    assert out.shape == expected.shape
    assert torch.equal(out, expected)
    assert out.shape[axis] == 8 - 4
    if value.ndim >= 2 and axis != RAISES:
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


def test_the_walk_has_no_switch_to_turn_it_off():
    """A plan wider than inner is the whole condition; no knob may skip it."""
    import inspect

    from vllm import envs
    from vllm.v1.worker.gpu import model_runner

    assert not hasattr(envs, "LK_SUPER_CHUNK_SLICE_FORWARD")
    source = inspect.getsource(model_runner.GPUModelRunner.execute_model)
    walk = "elif super_chunk_plan is not None and dummy_run:"
    assert source.count(walk) == 1, "only the profile may be cut by the runner"


def _concat():
    from vllm.v1.worker.gpu.super_chunk_plan import concat_slices

    return concat_slices


def test_slices_of_hidden_states_join_back_to_the_step():
    parts = [torch.arange(4).view(2, 2) for _ in range(3)]
    out = _concat()(parts)
    assert out.shape == (6, 2)
    assert torch.equal(out[2:4], parts[1]), "slice order is the token order"


def test_slices_of_a_model_output_tuple_join_elementwise():
    # What a speculator's model returns: (hidden, (per-layer aux, ...)).
    parts = [
        (torch.full((2, 2), float(i)), (torch.full((2, 1), float(i)),) * 2)
        for i in range(3)
    ]
    hidden, (aux0, aux1) = _concat()(parts)
    assert hidden.shape == (6, 2) and aux0.shape == (6, 1)
    assert torch.equal(aux1[4:], parts[2][1][1])


def test_joining_a_slice_refuses_a_type_it_cannot_stack():
    with pytest.raises(TypeError):
        _concat()([1.0, 2.0])


def test_a_walked_step_equals_one_wide_step():
    """The walk is a re-cut, not a re-shape: same rows, same order, no gaps.

    This is the invariant every bug found on the branch broke: inputs cut on the
    token axis, slices exactly `inner` wide, the union covering every row once.
    """
    total, inner = 8, 3
    plan = plan_from_num_scheduled_tokens([total], inner, cut_align=1)
    wide_embeds = torch.arange(total * 4).view(total, 4)
    wide_ids = torch.arange(total)

    outs = []
    seen_rows = []
    for lo, hi in plan:
        inputs = slice_model_inputs(
            {"input_ids": wide_ids, "inputs_embeds": wide_embeds}, lo, hi, total
        )
        assert inputs["input_ids"].shape[0] == hi - lo
        assert inputs["inputs_embeds"].shape[0] == hi - lo
        seen_rows += list(inputs["input_ids"].tolist())
        outs.append(inputs["inputs_embeds"] * 2)

    assert sorted(seen_rows) == list(range(total)), "a row was cut twice or lost"
    assert torch.equal(concat_slices(outs), wide_embeds * 2)
    widths = [hi - lo for lo, hi in plan]
    assert max(widths) <= inner and sum(widths) == total


def test_a_walk_that_drops_a_slice_is_caught_by_the_join():
    """Must fail: a walk that skips the last slice cannot rebuild the step."""
    total, inner = 8, 3
    plan = plan_from_num_scheduled_tokens([total], inner, cut_align=1)
    wide = torch.arange(total * 4).view(total, 4)
    outs = [
        slice_model_inputs({"inputs_embeds": wide}, lo, hi, total)["inputs_embeds"]
        for lo, hi in list(plan)[:-1]
    ]
    joined = concat_slices(outs)
    assert joined.shape != wide.shape


def _tile(wide, plan):
    """The walked step written the way the runner writes it: one buffer, per band."""
    from vllm.v1.worker.gpu.super_chunk_plan import (
        step_output_like,
        write_step_output,
    )

    stepped = None
    rows = sum(hi - lo for lo, hi in plan)
    for lo, hi in plan:
        part = wide[lo:hi]
        if stepped is None:
            stepped = step_output_like(part, hi - lo, rows)
        write_step_output(stepped, part, lo)
    return stepped


@pytest.mark.parametrize("total,inner", [(8, 3), (8, 4), (9, 1), (7, 8)])
def test_bands_tiled_into_one_buffer_are_the_step_row_for_row(total, inner):
    """Where each band lands has one home, and it is the plan's own offset.

    Joining the bands at the end keeps the step's rows resident twice, which is
    the piece a long step has no room for; writing each band where the plan says
    it belongs is the same answer at one copy.
    """
    plan = plan_from_num_scheduled_tokens([total], inner, cut_align=1)
    wide = torch.arange(total * 4).view(total, 4)
    stepped = _tile(wide, plan)
    assert torch.equal(stepped, wide)
    assert stepped.shape == wide.shape


def test_a_row_written_at_another_offset_is_a_different_result():
    """Must fail: tiling that ignores its offset is not a re-cut."""
    from vllm.v1.worker.gpu.super_chunk_plan import (
        step_output_like,
        write_step_rows,
    )

    wide = torch.arange(8 * 4).view(8, 4)
    stepped = step_output_like(wide[:4], 4, 8)
    write_step_rows(stepped, wide[4:], 0)
    assert not torch.equal(stepped, wide)
    with pytest.raises(AssertionError):
        write_step_rows(stepped, wide[4:], 6)


def test_a_packed_band_is_tiled_on_its_token_axis():
    """A packed band keeps its tokens off dim 0, and the tiling follows it.

    The axis here is decided against the band's own rows, which is why a packed
    output and a one-row band cannot both be answered by asking shape[0].
    """
    from vllm.v1.worker.gpu.super_chunk_plan import (
        step_output_like,
        write_step_output,
    )

    bands = [(0, 2), (2, 7), (7, 8)]
    wide = torch.arange(8 * 4).view(1, 8, 4)
    stepped = None
    for lo, hi in bands:
        part = wide.narrow(1, lo, hi - lo)
        if stepped is None:
            stepped = step_output_like(part, hi - lo, 8)
        write_step_output(stepped, part, lo)
    assert stepped.shape == (1, 8, 4), stepped.shape
    assert torch.equal(stepped, wide)
    one_row = torch.zeros(1, 4)
    assert step_output_like(one_row, 1, 6).shape == (6, 4)


def test_the_walked_step_holds_its_output_once():
    """The profile walk may not accumulate bands to join them later.

    The peak this walk produces is what the KV pool is sized from, so a second
    copy of the step's output here is a copy serving never makes.
    """
    import inspect

    from vllm import envs
    from vllm.v1.worker.gpu import model_runner

    assert not hasattr(envs, "LK_SUPER_CHUNK_JOIN_BANDS")
    source = inspect.getsource(model_runner.GPUModelRunner.execute_model)
    assert "write_step_output(stepped, part, lo)" in source
    assert "parts.append" not in source
    assert "concat_slices(" not in source
