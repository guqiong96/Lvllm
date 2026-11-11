# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline gate for the single LK_* prefill-precision knob.

Mirrors the sglang policy (``sglang.srt.utils.lk_moe_env``) so one script line
means the same thing in both stacks. Every assertion has a matching
"must differ" control: a resolver that always returned the same string would
pass a naive table test, so each case also pins the answer the *opposite*
inputs must produce.
"""

import warnings

import pytest

from vllm.utils.lk_moe_env import (
    engine_quant_supported,
    get_gpu_prefill_quant,
    resolve_gpu_prefill_quant,
    envs,
)


@pytest.fixture(autouse=True)
def _clean_lk_env(monkeypatch):
    for name in (
        "LK_GPU_PREFILL_QUANT",
        "LK_GPU_PREFILL_SM120_W4A4",
        "LK_GPU_PREFILL_ENGINE",
        "LK_GPU_PREFILL_MIN_TOKENS",
        "LK_GPU_PREFILL_WAVE_EXPERTS",
    ):
        monkeypatch.delenv(name, raising=False)


def resolve(requested, engine, fmt, sm120):
    return resolve_gpu_prefill_quant(requested, engine, fmt, sm120)


def test_auto_never_picks_w4a4():
    # auto is the safe default even where the fast mode exists...
    assert resolve("auto", "cutlass", "nvfp4", True) == "w4a16"
    # ...and the explicit request does pick it, so the test is not vacuous.
    assert resolve("w4a4", "cutlass", "nvfp4", True) == "w4a4"


def test_w4a4_needs_the_sm120_family():
    # Control for the case below: same request on SM120 resolves to w4a4.
    assert resolve("w4a4", "cutlass", "nvfp4", True) == "w4a4"
    # Off SM120 the pair is not implemented: degrade to the safe mode.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert resolve("w4a4", "cutlass", "nvfp4", False) == "w4a16"
    assert any("not implemented" in str(w.message) for w in caught)


def test_flashinfer_w4a4_is_nvfp4_only():
    # Control: flashinfer does implement w4a4 for nvfp4 on SM120.
    assert resolve("w4a4", "flashinfer", "nvfp4", True) == "w4a4"
    # MXFP4 needs a swizzled SF mirror that kernel lacks -> safe mode.
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        assert resolve("w4a4", "flashinfer", "mxfp4", True) == "w4a16"


def test_cutlass_w4a4_reads_both_4bit_families():
    # lk_moe 2.8.5 taught the cutlass engine the MXFP4 scale-block repack.
    assert resolve("w4a4", "cutlass", "nvfp4", True) == "w4a4"
    assert resolve("w4a4", "cutlass", "mxfp4", True) == "w4a4"
    # Control inside the same engine: triton never had a 4-bit activation path.
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        assert resolve("w4a4", "triton", "nvfp4", True) == "w4a16"


def test_mode_illegal_for_the_weight_format_raises():
    with pytest.raises(ValueError, match="not valid for nvfp4"):
        resolve("w8a8", "cutlass", "nvfp4", True)
    # Control: the same mode is legal for fp8 weights.
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        assert resolve("w8a8", "cutlass", "fp8", True) == "w8a16"


def test_unknown_weight_format_raises():
    with pytest.raises(ValueError, match="unknown prefill weight format"):
        resolve("auto", "cutlass", "int2", True)


def test_unknown_requested_mode_raises(monkeypatch):
    monkeypatch.setenv("LK_GPU_PREFILL_QUANT", "w2a2")
    with pytest.raises(ValueError, match="LK_GPU_PREFILL_QUANT"):
        get_gpu_prefill_quant()


def test_retired_var_raises(monkeypatch):
    monkeypatch.setenv("LK_GPU_PREFILL_SM120_W4A4", "1")
    with pytest.raises(ValueError, match="retired"):
        get_gpu_prefill_quant()
    # Control: unset, the same call is fine.
    monkeypatch.delenv("LK_GPU_PREFILL_SM120_W4A4")
    assert get_gpu_prefill_quant() == "auto"


def test_engine_matrix_has_no_extra_pairs():
    # The table is the only source of truth: anything not listed is unimplemented.
    assert not engine_quant_supported("cutlass", "w8a8", "fp8", True)
    # Control: a listed pair is supported.
    assert engine_quant_supported("cutlass", "w4a16", "nvfp4", False)


def test_min_tokens_default_is_the_sglang_value():
    # 1.7.5 doctrine: the tier is on out of the box, 1024 is the batch gate.
    assert envs.LK_GPU_PREFILL_MIN_TOKENS.get() == 1024


def test_wave_experts_is_cutlass_only(monkeypatch):
    from vllm.utils.lk_moe_env import get_prefill_wave_experts

    monkeypatch.setenv("LK_GPU_PREFILL_WAVE_EXPERTS", "64")
    monkeypatch.setenv("LK_GPU_PREFILL_ENGINE", "flashinfer")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert get_prefill_wave_experts() == -1
    assert any("cutlass-only" in str(w.message) for w in caught)
    # Control: the same width is kept for the engine that implements it.
    monkeypatch.setenv("LK_GPU_PREFILL_ENGINE", "cutlass")
    assert get_prefill_wave_experts() == 64
