# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Only the lk_moe GPU-prefill tier stays out of graph capture.

The drafter's own passes take graphs the way the configured decode mode asks; a
frozen GPU-prefill chunk, which registers host-side staging work, must not open
inside a capture. Measured 2026-11-11 on 2x5060 Ti: a wide prefill captured that
way left one card at 100% and the other at 0% for 13 minutes.
"""

from contextlib import contextmanager

import pytest
import torch

from vllm.utils import lk_moe_env


@pytest.fixture
def gpu_prefill_tier(monkeypatch):
    """Pretend the GPU-prefill tier is on, and record every window it opened."""
    opened = []

    @contextmanager
    def frozen_chunk(stream=None):
        opened.append(torch.cuda.is_current_stream_capturing())
        yield

    monkeypatch.setattr(
        lk_moe_env, "get_lk_moe_config", lambda: type("C", (), {"gpu_prefill_enabled": True})
    )
    import lk_moe.prefill_cutlass as cutlass

    monkeypatch.setattr(cutlass, "frozen_chunk", frozen_chunk)
    return opened


def test_a_frozen_chunk_opens_for_a_prefill_forward(gpu_prefill_tier):
    with lk_moe_env.lk_prefill_frozen_chunk():
        pass

    assert gpu_prefill_tier == [False]


def test_a_frozen_chunk_stays_out_of_a_graph_capture(gpu_prefill_tier, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert torch.cuda.is_current_stream_capturing()
    with lk_moe_env.lk_prefill_frozen_chunk():
        pass

    assert gpu_prefill_tier == []
