# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The shared index buffer must span the width ONE forward carries.

The indexer scores a whole super-chunk in one call, so a buffer sized by the
scheduler's inner width is written past its end by the band that starts beyond
it. That shape reads as an earlier layer's non-finite output, never as an
out-of-bounds error, because a slice at a row past the end is empty: the kernel
is handed a pointer and a row count that no longer agree.
"""

import pytest

from vllm.config.scheduler import SchedulerConfig
from vllm.utils.lk_moe_env import get_index_topk_buffer_rows

INNER = 1024
SUB_M = 16384


@pytest.fixture
def tier_on(monkeypatch):
    """The GPU-prefill tier, armed the way a recipe arms it."""
    monkeypatch.setenv("LK_MOE_HYBRID_ENABLED", "1")
    monkeypatch.setenv("LK_GPU_PREFILL_MIN_TOKENS", "1024")
    monkeypatch.setenv("LK_GPU_PREFILL_SUB_M", str(SUB_M))


def _sched(inner: int) -> SchedulerConfig:
    return SchedulerConfig(
        max_num_batched_tokens=inner,
        max_model_len=inner,
        is_encoder_decoder=False,
    )


def test_a_super_chunk_widens_the_index_buffer(tier_on):
    assert get_index_topk_buffer_rows(_sched(INNER)) == SUB_M


def test_the_inner_width_is_enough_without_a_super_chunk(monkeypatch):
    monkeypatch.setenv("LK_MOE_HYBRID_ENABLED", "0")
    monkeypatch.setenv("LK_GPU_PREFILL_SUB_M", str(SUB_M))
    assert get_index_topk_buffer_rows(_sched(2 * INNER)) == 2 * INNER
