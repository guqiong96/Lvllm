# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A slice walk must lay its rows out on the plan, not on its own widths.

Every component that walks a super-chunk forward one slice at a time needs the
row range of each slice. Those walks used to build the ranges from each slice's
own ``num_actual_tokens`` and only check that the *sum* matched the buffer.
That is not enough: slice c nine rows short plus a later slice nine rows long
still adds up, while every slice in between writes rows it never read and the
first nine rows of slice c+1 keep whatever the output buffer held. qwen38_tp2_3090
showed exactly that on 2026-11-13 -- nine non-finite rows starting at row 1024,
the first row of the second slice, with every module of the preceding layer
clean.

``slice_row_ranges`` makes the plan authoritative and reports the slice that
disagrees. These tests pin both halves: a matching chain lays out on the plan,
and a chain that keeps the same total while being off per slice is refused.
"""

from __future__ import annotations

import pytest

from vllm.v1.worker.gpu.super_chunk_plan import (
    SuperChunkPlan,
    compute_token_bounds,
    slice_row_ranges,
)


def _plan(total: int, inner: int) -> SuperChunkPlan:
    return SuperChunkPlan(
        inner=inner,
        num_tokens=total,
        bounds=compute_token_bounds(total, inner, [total]),
    )


def test_matching_widths_lay_out_on_the_plan():
    plan = _plan(3520, 1024)
    widths = [hi - lo for lo, hi in plan]
    assert widths == [1024, 1024, 1024, 448]
    assert slice_row_ranges(widths, 3520, plan) == list(plan)


def test_the_sum_alone_is_not_enough():
    """The must-fail control: same total, different slices.

    This is the shape the old sum-only check accepted -- 3200 rows over four
    slices, with the first one nine rows short and the last nine rows long.
    """
    plan = _plan(3200, 1024)
    shifted = [1015, 1024, 1024, 137]
    assert sum(shifted) == sum(hi - lo for lo, hi in plan) == 3200

    with pytest.raises(ValueError, match="slice 0 carries 1015 rows"):
        slice_row_ranges(shifted, 3200, plan)


def test_a_short_slice_is_named_not_smoothed_over():
    plan = _plan(2048, 1024)
    with pytest.raises(ValueError, match="slice 1 carries 1015 rows"):
        slice_row_ranges([1024, 1015], 2048, plan)


def test_without_a_plan_the_sum_still_has_to_cover_the_batch():
    # Plain steps (no super-chunk) never reach this, but a caller that has no
    # plan must still not lay out a chain that misses rows.
    assert slice_row_ranges([1024, 448], 1472) == [(0, 1024), (1024, 1472)]
    with pytest.raises(ValueError, match="cover 1472 rows but the batch has 2048"):
        slice_row_ranges([1024, 448], 2048)


def test_one_wide_call_is_a_single_range():
    plan = _plan(1024, 1024)
    assert len(plan) == 1
    assert slice_row_ranges([1024], 1024, plan) == [(0, 1024)]
