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
    _PREFILL_QUANT_NOTED,
    engine_quant_supported,
    get_gpu_prefill_quant,
    resolve_gpu_prefill_quant,
    resolve_layer_prefill_quant,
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
    # The note is said once per process, so no case may inherit another
    # module's history: an empty cache is the only honest starting point.
    _PREFILL_QUANT_NOTED.clear()


def resolve(requested, engine, fmt, sm120, *, explicit):
    return resolve_gpu_prefill_quant(
        requested, engine, fmt, sm120, explicit=explicit
    )


def test_auto_is_retired_and_the_default_is_the_safe_mode():
    # `auto` was retired 2026-11-18 on both stacks: an alias that chooses a
    # precision is a second knob wearing the first one's name.
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("LK_GPU_PREFILL_QUANT", "auto")
    with pytest.raises(ValueError, match="was retired"):
        get_gpu_prefill_quant()
    # Control: unset, the same call gives the safe mode...
    monkeypatch.delenv("LK_GPU_PREFILL_QUANT")
    assert get_gpu_prefill_quant() == "w4a16"
    # ...and naming the fast mode still gets it.
    monkeypatch.setenv("LK_GPU_PREFILL_QUANT", "w4a4")
    assert get_gpu_prefill_quant() == "w4a4"
    monkeypatch.undo()


def test_w4a4_needs_the_sm120_family():
    # Control for the case below: same request on SM120 resolves to w4a4.
    assert resolve("w4a4", "cutlass", "nvfp4", True, explicit=True) == "w4a4"
    # Off SM120 the pair is not implemented.  This used to warn and run w4a16,
    # which is how a recipe loses its precision knob and still looks healthy;
    # the doctrine is now that an unsupported combination stops the boot.
    with pytest.raises(ValueError, match="not implemented"):
        resolve("w4a4", "cutlass", "nvfp4", False, explicit=True)


def test_flashinfer_w4a4_is_nvfp4_only():
    # Control: flashinfer does implement w4a4 for nvfp4 on SM120.
    assert resolve("w4a4", "flashinfer", "nvfp4", True,
               explicit=True) == "w4a4"
    # MXFP4 needs a swizzled SF mirror that kernel lacks: the message names the
    # engine to switch to, because that is the next thing the reader asks.
    with pytest.raises(ValueError, match="NVFP4-only"):
        resolve("w4a4", "flashinfer", "mxfp4", True, explicit=True)


def test_cutlass_w4a4_reads_both_4bit_families():
    # lk_moe 2.8.5 taught the cutlass engine the MXFP4 scale-block repack.
    assert resolve("w4a4", "cutlass", "nvfp4", True, explicit=True) == "w4a4"
    assert resolve("w4a4", "cutlass", "mxfp4", True, explicit=True) == "w4a4"
    # Control inside the same engine: triton never had a 4-bit activation path.
    with pytest.raises(ValueError, match="not implemented"):
        resolve("w4a4", "triton", "nvfp4", True, explicit=True)


def test_the_knob_does_not_address_non_4bit_weights():
    # W4A16 / W4A4 say how 4-bit weights are read, so an fp8 set is not at odds
    # with a request nobody made; the note is for the one that was named.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert resolve("w4a4", "cutlass", "fp8", True,
                       explicit=True) == "w8a16"
    assert any("does not address fp8" in str(w.message) for w in caught)
    # Control: the default needs no warning, and a 4-bit format does take it.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert resolve("w4a16", "cutlass", "bf16", False,
                       explicit=False) == "w16a16"
    assert not [w for w in caught if "does not address" in str(w.message)]
    # Control for the case above: the same value IS a request once the recipe
    # names it, so silence there would mean the note can never fire.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert resolve("w4a16", "cutlass", "bf16", False,
                       explicit=True) == "w16a16"
        assert resolve("w4a4", "cutlass", "nvfp4", True,
                       explicit=True) == "w4a4"
    assert any("does not address bf16" in str(w.message) for w in caught)
    assert not [w for w in caught
                if "does not address nvfp4" in str(w.message)]


def test_a_layer_without_4bit_weights_stays_quiet_on_the_default(monkeypatch):
    monkeypatch.delenv("LK_GPU_PREFILL_QUANT", raising=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert resolve_layer_prefill_quant("fp8", "cutlass") == "w8a16"
    assert not [w for w in caught if "does not address" in str(w.message)]


def test_the_same_layer_speaks_once_the_recipe_named_w4a4(monkeypatch):
    # Control for the case above, through the one production caller: the bit
    # that decides the note is the knob's own is_set(), not a guess at it.
    monkeypatch.setenv("LK_GPU_PREFILL_QUANT", "w4a4")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert resolve_layer_prefill_quant("fp8", "cutlass") == "w8a16"
    assert any("does not address fp8" in str(w.message) for w in caught)


def test_a_mode_outside_the_format_table_raises():
    # Guard kept honest: a value that no format can express is a bug, not a
    # mismatch, whatever the format says.
    with pytest.raises(ValueError, match="not valid for nvfp4"):
        resolve("w2a2", "cutlass", "nvfp4", True, explicit=True)


def test_unknown_weight_format_raises():
    with pytest.raises(ValueError, match="unknown prefill weight format"):
        resolve("w4a16", "cutlass", "int2", True, explicit=True)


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
    assert get_gpu_prefill_quant() == "w4a16"


def test_engine_matrix_has_no_extra_pairs():
    # The table is the only source of truth: anything not listed is unimplemented.
    assert not engine_quant_supported("cutlass", "w8a8", "fp8", True)
    # Control: a listed pair is supported.
    assert engine_quant_supported("cutlass", "w4a16", "nvfp4", False)


def test_quant_default_is_the_sglang_value():
    # One doctrine, one default: 1.7.5 set w4a16 as the value on both sides.
    assert envs.LK_GPU_PREFILL_QUANT.get() == "w4a16"
    assert get_gpu_prefill_quant.__doc__ is not None


def test_engine_names_are_a_closed_set():
    """A typo used to run cutlass quietly; the recipe then described an engine
    that was never loaded."""
    from vllm.utils.lk_moe_env import get_lk_moe_config

    monkeypatch = pytest.MonkeyPatch()
    for legal in ("cutlass", "triton", "flashinfer"):
        monkeypatch.setenv("LK_GPU_PREFILL_ENGINE", legal)
        assert get_lk_moe_config().prefill_engine_choice == legal
    # Trailing space is legal (parsed with strip); an unknown name is not.
    for illegal in ("FlashInfer2", "", "staging"):
        monkeypatch.setenv("LK_GPU_PREFILL_ENGINE", illegal or " ")
        with pytest.raises(ValueError, match="LK_GPU_PREFILL_ENGINE"):
            get_lk_moe_config().prefill_engine_choice
    monkeypatch.undo()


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
