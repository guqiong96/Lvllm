# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram staging width has to follow the forward width, not the inner chunk.

With the super-chunk on (LK_GPU_PREFILL_SUB_M > --max-num-batched-tokens) the
scheduler admits SUB_M tokens per step and every token-axis buffer is sized at
the width of one forward. The Engram staging rows are such a buffer, and sizing
them at the scheduler's max_num_batched_tokens alone made the first prefill
wider than the inner chunk abort on the lookup's "engram staging buffer too
small" assert.

It used to derive that width itself. These cases now drive the one function the
whole engine asks, through the environment, so a second derivation of the width
cannot pass them.
"""

import pytest

from vllm.models.deepseek_v41.common import engram as common
from vllm.utils import lk_moe_env

INNER = 1024


@pytest.fixture(autouse=True)
def _tier_on(monkeypatch):
    """The GPU-prefill tier, armed the way a recipe arms it."""
    monkeypatch.setenv("LK_MOE_HYBRID_ENABLED", "1")
    monkeypatch.setenv("LK_GPU_PREFILL_MIN_TOKENS", "1024")


def test_super_chunk_widens_the_staging(monkeypatch):
    monkeypatch.setenv("LK_GPU_PREFILL_SUB_M", "8192")
    assert common._staging_capacity(INNER) == 8192


def test_inner_chunk_is_the_width_without_the_super_chunk(monkeypatch):
    # Controls: the capacity must track the wider of the two, never the smaller.
    monkeypatch.delenv("LK_GPU_PREFILL_SUB_M", raising=False)
    assert common._staging_capacity(INNER) == INNER
    monkeypatch.setenv("LK_GPU_PREFILL_SUB_M", "512")
    assert common._staging_capacity(INNER) == INNER
    monkeypatch.setenv("LK_GPU_PREFILL_SUB_M", "512")
    assert common._staging_capacity(4096) == 4096


@pytest.mark.parametrize("sub_m", ["0", "512", "8192", "32768"])
@pytest.mark.parametrize("inner", [1024, 4096])
def test_the_staging_and_the_forward_agree_on_one_width(
    monkeypatch, sub_m: str, inner: int
):
    monkeypatch.setenv("LK_GPU_PREFILL_SUB_M", sub_m)
    assert common._staging_capacity(inner) == lk_moe_env.get_forward_token_width(
        inner), "the staging derives its width somewhere else than the engine"
