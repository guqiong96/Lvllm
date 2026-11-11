# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The draft's prefill CUDA graph must follow the configured prefill mode.

Every 5060 Ti recipe ships ``cudagraph_mode = FULL_DECODE_ONLY`` = ``(FULL,
NONE)``: decode graphs on, prefill graphs off. The speculator captured its
prefill/extend graph unconditionally anyway, and in that capture the lk_moe
GPU-prefill tier refuses to run (``should_use_gpu_prefill`` returns False while
capturing), so the wide prefill fell back to the CPU expert tier *inside* the
capture: host<->device traffic and synchronises while the peer rank was already
at the custom-all-reduce capture collective. Measured 2026-11-11 on 2x5060 Ti:
one card at 100%, the other at 0%, both ranks stuck for 13 minutes.
"""

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
    captures_draft_prefill,
)


def test_decode_only_does_not_capture_a_prefill_graph():
    # (FULL, NONE): decode graphs only. This is what every recipe ships.
    assert not captures_draft_prefill(CUDAGraphMode.FULL_DECODE_ONLY)
    assert not captures_draft_prefill(CUDAGraphMode.NONE)


def test_piecewise_still_counts_as_a_prefill_graph():
    # Control: PIECEWISE captures prefill pieces, so the draft graph must stay.
    # Without this, the gate would just be "never capture".
    assert captures_draft_prefill(CUDAGraphMode.PIECEWISE)


def test_full_and_piecewise_modes_still_capture():
    # Control: the gate must not disable the capture where the mode asks for a
    # prefill graph, otherwise this would just be "capture nothing".
    assert captures_draft_prefill(CUDAGraphMode.FULL)
    assert captures_draft_prefill(CUDAGraphMode.FULL_AND_PIECEWISE)
