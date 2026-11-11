# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The paged-KV page-index build must refuse inconsistent sizes.

``_copy_page_indices_kernel`` launches ``num_reqs`` blocks and each copies
``num_blocks[r]`` page ids out of ``block_table[row, :]`` into the page buffer.
When any of those four numbers disagree the Triton kernel faults with a bare
"illegal memory access" and no indication of which one was wrong -- measured
2026-11-11 on qwen3.6 x2 5060Ti, per-slice (super-chunk) build with fp8 KV.
"""

import numpy as np
import pytest

from vllm.v1.attention.backends.flashinfer import check_paged_kv_bounds


def check(**kw):
    base = dict(
        num_blocks_np=np.array([4, 0], dtype=np.int32),
        num_actual_pages=4,
        page_capacity=256,
        block_table_pages=8,
        num_reqs=2,
        block_table_rows=2,
    )
    base.update(kw)
    check_paged_kv_bounds(**base)


def test_consistent_sizes_pass():
    check()


def test_more_requests_than_block_table_rows_is_refused():
    with pytest.raises(ValueError, match="block table with 1 rows"):
        check(num_reqs=2, block_table_rows=1)


def test_more_pages_than_the_buffer_holds_is_refused():
    with pytest.raises(ValueError, match="buffer holds 2"):
        check(num_actual_pages=4, page_capacity=2)


def test_more_pages_per_request_than_the_block_table_has_is_refused():
    # The control that matters most: a row asking for more page ids than the
    # block table has columns is what read past the end of the table.
    with pytest.raises(ValueError, match="needs 4 pages per request"):
        check(num_blocks_np=np.array([4, 1], dtype=np.int32), block_table_pages=3)


def test_padding_rows_after_num_reqs_are_ignored():
    # The page buffer is reused across steps; only the first num_reqs entries
    # describe this build, and stale large values behind them must not refuse.
    check(num_blocks_np=np.array([4, 0, 999], dtype=np.int32))
