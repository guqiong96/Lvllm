# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The compile range must cover the width ONE forward carries."""

import pytest

from vllm.config import VllmConfig
from vllm.config.compilation import CompilationConfig
from vllm.config.scheduler import SchedulerConfig

INNER = 1024


@pytest.fixture(autouse=True)
def _tier_on(monkeypatch):
    """The GPU-prefill tier, armed the way a recipe arms it."""
    monkeypatch.setenv("LK_MOE_HYBRID_ENABLED", "1")
    monkeypatch.setenv("LK_GPU_PREFILL_MIN_TOKENS", "1024")


def _config() -> VllmConfig:
    return VllmConfig(
        compilation_config=CompilationConfig(),
        scheduler_config=SchedulerConfig(
            max_num_batched_tokens=INNER,
            max_model_len=INNER,
            is_encoder_decoder=False,
        ),
    )


def test_super_chunk_widens_the_compile_range_beyond_the_inner_width(monkeypatch):
    monkeypatch.setenv("LK_GPU_PREFILL_SUB_M", "8192")
    assert _config().compilation_config.compile_ranges_endpoints == [8192]


def test_inner_width_is_the_bound_without_the_super_chunk(monkeypatch):
    # Controls: the bound must track the wider of the two, never the smaller.
    monkeypatch.delenv("LK_GPU_PREFILL_SUB_M", raising=False)
    assert _config().compilation_config.compile_ranges_endpoints == [INNER]
    monkeypatch.setenv("LK_GPU_PREFILL_SUB_M", "512")
    assert _config().compilation_config.compile_ranges_endpoints == [INNER]
