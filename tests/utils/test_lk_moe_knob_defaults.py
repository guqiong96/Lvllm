# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Every knob has a stated default, and a new one cannot appear without one.

An unset environment is the state every launch recipe starts from, so the default
IS the shipped behaviour. The table is hand-written on purpose: comparing the leaf
against itself proves only that the file parses, so each entry states what the
recipe baseline asks for, and a knob that arrives with no entry stops this test
rather than shipping unmentioned by anything.
"""

from __future__ import annotations

import pytest

from vllm.utils import lk_moe_env

# name -> the value an empty environment must answer with.
DOCUMENTED_DEFAULTS = {
    # Master and the CPU/NUMA tier.
    "LK_MOE_HYBRID_ENABLED": False,
    "LK_NUMA_INTERLEAVE": True,
    "LK_MOE_LAYERWISE_LOAD": False,
    "LK_THREAD_BINDING": "NUMA_NODE",
    "LK_POWER_SAVING": False,
    # Layer placement: unset means nothing is resident, and the draft must never
    # inherit the main stack's table.
    "LK_GPU_RESIDENT_MOE_LAYERS": None,
    "LK_GPU_RESIDENT_MOE_LAYERS_SPEC": None,
    "LK_GPU_RESIDENT_MOE_LAYERS_MTP": None,
    "LK_GPU_RESIDENT_MOE_LAYERS_DSPARK": None,
    # GPU-prefill tier: on out of the box above one scheduler chunk, and the
    # super-chunk CAP is off until a recipe asks for it.
    "LK_GPU_PREFILL_MIN_TOKENS": 1024,
    "LK_GPU_PREFILL_ENGINE": "cutlass",
    "LK_GPU_PREFILL_SUB_M": 0,
    "LK_GPU_PREFILL_D_SLOTS": 0,
    "LK_GPU_PREFILL_WAVE_EXPERTS": -1,
    "LK_GPU_PREFILL_QUANT": "w4a16",
    # Cache half: zero rows, so the cache is off while the prefill tier stays on.
    "LK_POOL_SLOTS": 0,
    "LK_POOL_DRAFT_SLOTS": 0,
    "LK_POOL_WINDOW": 32,
    "LK_POOL_INFLIGHT": 16,
    "LK_POOL_DECODE": None,
    "LK_POOL_LOG": 0,
    "LK_ROUTE_PROBE": False,
    "LK_POOL_DET_SPLIT": False,
    "LK_POOL_SPLIT_PROBE": False,
    "LK_POOL_ROW_CONTRACT": False,
    "LK_POOL_EXPLICIT_SUM": None,
    "LK_POOL_PUBLISH_AGE": False,
    "LK_POOL_LANE_JOIN": False,
    "LK_POOL_STEP_LOG": False,
    # Draft verify, mailbox, diagnostics.
    "LK_VERIFY_RESIDENT": 1,
    "LK_VERIFY_PUMP": False,
    "LK_HF_MBOX": 1,
    "LK_DIAG_DUMPS": False,
    "LK_PLE_WHOLE_WINDOW": True,
    "LK_SYNC_STAGES": False,
    "LK_VRAM_LEDGER": False,
    "LK_SUPER_CHUNK_NO_LOOPS": False,
    "LK_SUPER_CHUNK_CENSUS": False,
    "LK_SUPER_CHUNK_TRACE": False,
    "LK_ENGRAM_NVME": False,
    "LK_ENGRAM_NVME_CACHE_MB": 1024,
    "LK_ENGRAM_NVME_STAGING_MB": 128,
    "LK_NVME_DIRECT": False,
    "LK_ENGRAM_GATE_SOFT_US": 300_000,
    "LK_NVME_CACHE_MB": 1024,
    "LK_PP_DEBUG": False,
    "LK_GPU_PREFILL_CHECK": False,
}

# A retired name is not a knob: unset is its only legal state, and the raise when
# it is set is pinned by test_lk_moe_env_quant.py::test_retired_var_raises.
RETIRED = {"LK_GPU_PREFILL_SM120_W4A4": "LK_GPU_PREFILL_QUANT"}


@pytest.fixture(autouse=True)
def _empty_environment(monkeypatch):
    for name in dir(lk_moe_env.envs):
        if name.startswith("LK_"):
            monkeypatch.delenv(name, raising=False)


def _declared() -> list[str]:
    return sorted(n for n in dir(lk_moe_env.envs) if n.startswith("LK_"))


def test_the_table_names_every_knob_the_leaf_declares():
    named = set(DOCUMENTED_DEFAULTS) | set(RETIRED)
    missing = [n for n in _declared() if n not in named]
    extra = [n for n in named if not hasattr(lk_moe_env.envs, n)]
    assert not missing, f"knobs with no stated default: {missing}"
    assert not extra, f"the table names knobs the leaf does not declare: {extra}"


def test_a_retired_name_arms_nothing_when_unset():
    # Unset, a retired name answers as if nobody ever asked for the feature it
    # used to switch; set, it stops the boot (named by test_lk_moe_env_quant).
    for name in RETIRED:
        assert not getattr(lk_moe_env.envs, name).is_set(), f"{name} is set here"
        assert not getattr(lk_moe_env.envs, name).get(), (
            f"{name} is retired but still arms something when unset")


@pytest.mark.parametrize("name", sorted(DOCUMENTED_DEFAULTS))
def test_an_unset_environment_answers_the_documented_default(name: str):
    field = getattr(lk_moe_env.envs, name)
    assert not field.is_set(), f"{name} is set in this environment"
    assert field.get() == DOCUMENTED_DEFAULTS[name], (
        f"{name}: shipped behaviour answers {field.get()!r}, the recipe baseline "
        f"says {DOCUMENTED_DEFAULTS[name]!r}")


def test_the_reader_notices_a_default_that_flipped(monkeypatch):
    # Control for the case above: the assertion has to fail when the leaf and the
    # table disagree, and it has to be the table that is stale here.
    monkeypatch.setattr(lk_moe_env.envs.LK_POOL_SLOTS, "default", 7)
    assert lk_moe_env.envs.LK_POOL_SLOTS.get() == 7
    assert DOCUMENTED_DEFAULTS["LK_POOL_SLOTS"] == 0
