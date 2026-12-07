# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A step cut into bands must join back row for row, on every axis convention.

Super-chunk runs one step as several bands and joins their outputs. Every band
addresses rows through `slice_model_inputs`, which cuts each per-token input on
the axis `_token_axis` names for it (1-D on 0, a leading length-1 batch axis on
1, `positions` on -1). A cut on the wrong axis, or a key the slicer forgets,
does not raise: it feeds the band some other band's rows and the run produces
plausible text from the wrong tokens. So the join is compared byte for byte, and
each check carries the assertion that shows the comparison can fail.
"""

import pytest
import torch

from vllm.v1.worker.gpu.super_chunk_plan import (
    _token_axis,
    concat_slices,
    slice_model_inputs,
    slice_row_ranges,
)

pytestmark = pytest.mark.cpu_test

TOTAL = 40
BANDS = [(0, 16), (16, 24), (24, 40)]


class _Shared:
    """Anything that is not a per-token input: one object for every band."""


def _inputs():
    return {
        "input_ids": torch.arange(TOTAL, dtype=torch.int64),
        "positions": torch.arange(3 * TOTAL, dtype=torch.int64).reshape(3, TOTAL),
        "inputs_embeds": torch.arange(TOTAL * 4, dtype=torch.float32).reshape(TOTAL, 4),
        "shared": _Shared(),
    }



def test_every_band_cut_joins_back_to_the_original_bytes():
    src = _inputs()
    parts = [slice_model_inputs(src, lo, hi, TOTAL) for lo, hi in BANDS]
    for key in ("input_ids", "positions", "inputs_embeds"):
        axis = _token_axis(src[key], key, TOTAL)
        joined = torch.cat([part[key] for part in parts], dim=axis)
        assert torch.equal(joined, src[key]), f"{key} did not survive the cut on axis {axis}"
        assert joined.shape == src[key].shape
    # Sensitivity: one band short has to break the same comparison.
    short = torch.cat([part["input_ids"] for part in parts[1:]], dim=0)
    assert not torch.equal(short, src["input_ids"])


def test_the_batch_leading_axis_is_the_one_that_is_cut():
    src = _inputs()
    src["inputs_embeds"] = (
        torch.arange(TOTAL * 4, dtype=torch.float32).reshape(TOTAL, 4).unsqueeze(0)
    )
    parts = [slice_model_inputs(src, lo, hi, TOTAL) for lo, hi in BANDS]
    for part in parts:
        assert part["inputs_embeds"].shape == (1, part["inputs_embeds"].shape[1], 4)
    joined = torch.cat(
        [part["inputs_embeds"] for part in parts],
        dim=_token_axis(src["inputs_embeds"], "inputs_embeds", TOTAL),
    )
    assert torch.equal(joined, src["inputs_embeds"])
    assert joined.shape == (1, TOTAL, 4)  # cut on axis 1, not 0


def test_a_shared_entry_is_passed_through_not_copied():
    src = _inputs()
    part = slice_model_inputs(src, 0, 8, TOTAL)
    assert part["shared"] is src["shared"]


def test_a_band_running_past_the_real_rows_is_cut_to_them():
    src = _inputs()
    part = slice_model_inputs(src, TOTAL - 10, 10 * TOTAL, TOTAL)
    assert part["input_ids"].shape == (10,)
    assert torch.equal(part["input_ids"], src["input_ids"][TOTAL - 10 :])


def test_a_tensor_without_the_step_rows_is_refused():
    src = _inputs()
    src["input_ids"] = torch.arange(TOTAL + 1, dtype=torch.int64)
    with pytest.raises(AssertionError, match="token axis"):
        slice_model_inputs(src, 0, 8, TOTAL)


def test_the_plan_wins_when_the_slice_agrees_with_it():
    # A misaligned walk whose widths still add up is refused, not laid out;
    # that refusal is `test_a_slice_the_plan_disagrees_with_names_itself`.
    assert slice_row_ranges([16, 8, 16], TOTAL, BANDS) == BANDS
    assert slice_row_ranges([16, 8, 16], TOTAL) == BANDS


def test_a_slice_the_plan_disagrees_with_names_itself():
    with pytest.raises(ValueError, match="slice 1 carries 9 rows"):
        slice_row_ranges([16, 9, 15], TOTAL, BANDS)
    # The same widths, checked against no plan, pass: the plan is the authority.
    with pytest.raises(ValueError, match="cover 40 rows but the batch has 41"):
        slice_row_ranges([16, 8, 16], TOTAL + 1)


def test_a_per_layer_tuple_is_joined_layer_by_layer():
    widths = [16, 16, 8]
    parts = [
        (torch.full((w, 2), i, dtype=torch.float32), torch.full((w, 1), i, dtype=torch.float32))
        for i, w in enumerate(widths)
    ]
    joined = concat_slices(parts)
    assert isinstance(joined, tuple) and len(joined) == 2
    assert joined[0].shape == (40, 2)
    assert torch.equal(joined[0][:16], torch.zeros(16, 2))
    assert torch.equal(joined[0][16:32], torch.ones(16, 2))
    assert not torch.equal(joined[0], torch.zeros(40, 2))


def test_an_unjoinable_output_is_an_error_not_a_quiet_none():
    with pytest.raises(TypeError, match="cannot join"):
        concat_slices([{"rows": 1}, {"rows": 2}])
