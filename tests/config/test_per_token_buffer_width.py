# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-token buffers must span the width ONE forward carries.

A shared per-token buffer sized by the scheduler's inner width is written past
its end by the band that starts beyond it. That reads as a later layer's
non-finite output, or as an illegal access in whichever neighbouring allocation
took the overflow -- never as an out-of-bounds error, because a slice at a row
past the end is empty and leaves the kernel with a pointer and a row count that
no longer agree.
"""

import pytest

from vllm.config.scheduler import SchedulerConfig
from vllm.utils.lk_moe_env import get_forward_token_width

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


def test_a_super_chunk_widens_a_per_token_buffer(tier_on):
    assert get_forward_token_width(_sched(INNER).max_num_batched_tokens) == SUB_M


def test_the_inner_width_is_enough_without_a_super_chunk(monkeypatch):
    monkeypatch.setenv("LK_MOE_HYBRID_ENABLED", "0")
    monkeypatch.setenv("LK_GPU_PREFILL_SUB_M", str(SUB_M))
    assert get_forward_token_width(_sched(2 * INNER).max_num_batched_tokens) == 2 * INNER
