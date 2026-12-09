# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Where a build's rows may start in a buffer every build of the step shares.

A slice's rows have to sit above the step's, and one slice's above another's, so
the first thought is to put a slice at `step_rows + slice_start`. Measured
2026-12-09 on DeepSeek-V4-Flash / 2x5060Ti, that is not enough: the kernels take
these rows as a tensor view and require a 16-byte-addressable pointer, and a
2177-row step cut into four bands put one band's map at row 16929 of an int32
buffer - 4-byte aligned - so the cute-DSL compressor store kernel refused it and
killed the worker (`Misaligned Tensor data on argument #1 ... token_to_req_indices`).
Every offline test of that tree passed, because they compared values, not addresses.

The cut cannot simply be rounded up to an aligned row either: the plan cuts on
request boundaries as well as on a grid, so two cuts can be one row apart and
would round to the same start, which is the collision the regions exist to avoid.

So the contract is that a slice gets one aligned slot per step row it may own.
"""

import pytest
import torch

from vllm.v1.attention.backend import (
    SUPER_CHUNK_REGION_ALIGN_BYTES,
    CommonAttentionMetadata,
    super_chunk_buffer_rows,
)

STEP_ROWS = 4096
_DTYPES = [torch.int32, torch.int64, torch.bool]
# 545 / 1090 / 1635 are the band starts of the step that failed, and 1 and 2 are
# the gaps a one-token request puts between two cuts.
SLICE_STARTS = [0, 1, 2, 3, 4, 545, 1090, 1635, STEP_ROWS - 1]


def _cm(slice_start):
    return CommonAttentionMetadata(
        query_start_loc=torch.zeros(1, dtype=torch.int32),
        query_start_loc_cpu=torch.zeros(1, dtype=torch.int32),
        num_reqs=0,
        seq_lens=torch.zeros(0, dtype=torch.int32),
        num_actual_tokens=0,
        max_query_len=0,
        max_seq_len=0,
        block_table_tensor=torch.empty(0, 0, dtype=torch.int32),
        slot_mapping=torch.empty(0, dtype=torch.int64),
        super_chunk_slice_start=slice_start,
    )


def _buffer(dtype):
    return torch.zeros(
        super_chunk_buffer_rows(STEP_ROWS, dtype), dtype=dtype, device="cpu"
    )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("slice_start", SLICE_STARTS)
def test_a_slices_first_row_is_16_byte_addressable(dtype, slice_start):
    buffer = _buffer(dtype)
    rows = _cm(slice_start).super_chunk_rows(buffer, STEP_ROWS)
    offset = rows.data_ptr() - buffer.data_ptr()
    assert offset % SUPER_CHUNK_REGION_ALIGN_BYTES == 0, (
        f"{dtype} slice at row {slice_start}: its region starts "
        f"{offset // dtype.itemsize} rows in, "
        "which no aligned kernel argument can be"
    )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_the_step_and_a_slice_never_name_the_same_row(dtype):
    buffer = _buffer(dtype)
    step = _cm(None).super_chunk_rows(buffer, STEP_ROWS)
    for slice_start in SLICE_STARTS:
        rows = _cm(slice_start).super_chunk_rows(buffer, STEP_ROWS)
        assert rows.data_ptr() >= step.data_ptr() + step.numel() * dtype.itemsize, (
            f"{dtype} slice at row {slice_start}: the whole-step build, which runs "
            "after it, would overwrite its rows"
        )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_two_slices_do_not_name_the_same_row(dtype):
    """Cuts one row apart are the case rounding an aligned start would break."""
    buffer = _buffer(dtype)
    for first in range(0, 24):
        a = _cm(first).super_chunk_rows(buffer, STEP_ROWS)
        b = _cm(first + 1).super_chunk_rows(buffer, STEP_ROWS)
        assert a.data_ptr() != b.data_ptr(), (
            f"{dtype}: the slices at rows {first} and {first + 1} share a region, "
            "so whichever build ran last answered for both"
        )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_every_slice_of_a_step_fits_and_keeps_its_own_rows(dtype):
    buffer = _buffer(dtype)
    for slice_start in SLICE_STARTS:
        rows = _cm(slice_start).super_chunk_rows(buffer, STEP_ROWS)
        assert rows.numel() == STEP_ROWS - slice_start, (
            f"{dtype} slice at row {slice_start}: {rows.numel()} rows for a step "
            f"with {STEP_ROWS - slice_start} rows left to name"
        )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_the_buffer_is_exactly_the_size_the_regions_need(dtype):
    """Nothing may write past what `super_chunk_buffer_rows` asked for."""
    buffer = _buffer(dtype)
    farthest = 0
    for slice_start in SLICE_STARTS:
        rows = _cm(slice_start).super_chunk_rows(buffer, STEP_ROWS)
        farthest = max(
            farthest,
            (rows.data_ptr() + rows.numel() * dtype.itemsize - buffer.data_ptr())
            // dtype.itemsize,
        )
    assert farthest <= buffer.numel(), (
        f"{dtype}: a slice wrote row {farthest} of a {buffer.numel()}-row buffer"
    )
