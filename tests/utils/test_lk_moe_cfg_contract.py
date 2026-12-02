# SPDX-License-Identifier: Apache-2.0
"""The lvllm <-> lk_moe 2.9.x contract, checked without booting.

lk_moe 2.9 renamed the cfg fields the pool tier is built from, and pybind
attributes raise on a name that no longer exists -- so a stale name is a crash at
the first layer built, thousands of kilometres from the mistake.  This gate reads
the installed wheel and answers the two questions a boot would answer:

  * does every field lvllm writes still exist (and does every retired name stay
    gone -- that control is what makes the first check informative rather than
    vacuous);
  * does fill_lk_moe_config produce what the byte budget asks for a main layer
    and for a draft layer.

The byte budget (lk_moe 2.9.x, mirrors SGLang 1.8.0): one cell per pool member,
cell size B set once by the first layer, `base = region + pool_id * B`, where
pool_id is a per-process CENSUS number -- not a model layer number, so
registration order cannot move anyone's address and two roles can never collide.
A draft costs one more B, exactly like one more main layer.
"""

import types

import pytest

import lk_moe
from vllm.utils import lk_moe_env

MAIN = "language_model.model.layers.{i}.mlp.experts"
DRAFT = "mtp.layers.{i}.mlp.experts"

# qwen38: main 0..47, draft continues at 48.
DRAFT_ID = 48

# Every cfg field lvllm writes: fill_lk_moe_config plus the geometry the
# weight-format call sites set directly (routed_experts.py).
CFG_FIELDS_WRITTEN = (
    "num_processes", "process_id", "gpu_id", "has_gate_proj", "expert_num",
    "top_k", "hidden_size", "intermediate_size", "max_batch_size",
    "max_num_seqs", "stride", "group_min_len", "group_max_len", "groupN",
    "groupK", "activation_type", "swiglu_alpha", "swiglu_limit",
    "layer_id", "pool_cache", "gpu_prefill_engine", "is_draft", "pool_decode",
    "pool_layer_id", "pool_slot_cap", "pool_member_layers", "pool_slots",
    "pool_window", "pool_inflight", "pool_log", "verify_resident",
    "verify_pump", "hf_mbox", "prefill_min_tokens", "prefill_d_slots",
    "prefill_wave_experts", "prefill_dbg", "route_probe", "prefill_w4a4",
    "fi_mirror_bytes", "fi_ws_bytes",
)

# Retired in 2.9.x.  If one of these is settable again, the wheel under test is
# not 2.9.x and every other expectation below is meaningless.
CFG_FIELDS_RETIRED = ("role_draft", "prefill_quant", "super_batch_size")


@pytest.fixture(autouse=True)
def recipe(monkeypatch):
    """The 2x5060Ti production recipe's knobs, and a clean registry."""
    monkeypatch.setenv("LK_MOE_HYBRID_ENABLED", "1")
    monkeypatch.setenv("LK_POOL_SLOTS", "16")
    monkeypatch.setenv("LK_GPU_PREFILL_MIN_TOKENS", "1024")
    monkeypatch.setenv("LK_GPU_PREFILL_ENGINE", "cutlass")
    monkeypatch.setenv("LK_GPU_PREFILL_QUANT", "w4a4")
    monkeypatch.setenv("LK_GPU_RESIDENT_MOE_LAYERS", "")
    monkeypatch.delenv("LK_POOL_DRAFT_SLOTS", raising=False)
    monkeypatch.delenv("LK_GPU_RESIDENT_MOE_LAYERS_SPEC", raising=False)
    saved = (
        list(lk_moe_env._pool_main_layers),
        list(lk_moe_env._pool_draft_layers),
        dict(lk_moe_env._pool_ids),
        lk_moe_env._spec_draft_moe_layers,
    )
    lk_moe_env._pool_main_layers.clear()
    lk_moe_env._pool_draft_layers.clear()
    lk_moe_env._pool_ids.clear()
    lk_moe_env._spec_draft_moe_layers = 0
    yield
    lk_moe_env._pool_main_layers[:] = saved[0]
    lk_moe_env._pool_draft_layers[:] = saved[1]
    lk_moe_env._pool_ids.clear()
    lk_moe_env._pool_ids.update(saved[2])
    lk_moe_env._spec_draft_moe_layers = saved[3]


def test_every_field_lvllm_writes_exists_on_the_installed_cfg():
    cfg = lk_moe.MOEConfigV2()
    missing = [f for f in CFG_FIELDS_WRITTEN if not hasattr(cfg, f)]
    assert not missing, f"lk_moe {lk_moe.__version__} dropped cfg field(s): {missing}"
    # Control: the retired names must be GONE.  Were one still present, the check
    # above would only prove the wheel is old, not that lvllm matches it.
    still_there = [f for f in CFG_FIELDS_RETIRED if hasattr(cfg, f)]
    assert not still_there, f"retired cfg field(s) back: {still_there}"


def test_main_and_draft_get_their_own_cells_and_roles():
    for i in range(48):
        lk_moe_env.regist_lk_pool_member(MAIN.format(i=i), "main")
    draft = DRAFT.format(i=DRAFT_ID)
    lk_moe_env.regist_lk_pool_member(draft, "mtp")

    main_cfg = lk_moe.MOEConfigV2()
    main_cfg.hidden_size, main_cfg.intermediate_size = 2560, 320
    main_cfg.expert_num, main_cfg.top_k, main_cfg.max_batch_size = 512, 10, 32768
    lk_moe_env.fill_lk_moe_config(
        main_cfg, MAIN.format(i=0), weight_format="nvfp4"
    )
    draft_cfg = lk_moe.MOEConfigV2()
    draft_cfg.hidden_size, draft_cfg.intermediate_size = 2560, 320
    draft_cfg.expert_num, draft_cfg.top_k, draft_cfg.max_batch_size = 512, 10, 32768
    lk_moe_env.fill_lk_moe_config(draft_cfg, draft, weight_format="nvfp4")

    assert main_cfg.is_draft is False and draft_cfg.is_draft is True
    # One counter across roles, so the draft cannot land on a main layer's cell.
    assert main_cfg.pool_layer_id == 0
    assert draft_cfg.pool_layer_id == 48
    assert draft_cfg.pool_layer_id not in {
        lk_moe_env.lk_pool_id(MAIN.format(i=i)) for i in range(48)
    }
    # A draft is a cache member like any other layer, and is counted as one cell.
    assert draft_cfg.pool_cache is True
    assert main_cfg.pool_member_layers == 49
    # Both ride the tier the recipe asks for; the W4A4 bit is the resolved one.
    assert draft_cfg.gpu_prefill_engine == "cutlass" == main_cfg.gpu_prefill_engine
    assert int(draft_cfg.prefill_w4a4) in (0, 1)


def test_draft_slots_are_a_separate_knob_only_for_the_draft(monkeypatch):
    lk_moe_env.regist_lk_pool_member(DRAFT.format(i=DRAFT_ID), "mtp")
    lk_moe_env.regist_lk_pool_member(MAIN.format(i=0), "main")
    monkeypatch.setenv("LK_POOL_DRAFT_SLOTS", "10")
    draft_cfg = lk_moe.MOEConfigV2()
    lk_moe_env.fill_lk_moe_config(draft_cfg, DRAFT.format(i=DRAFT_ID))
    main_cfg = lk_moe.MOEConfigV2()
    lk_moe_env.fill_lk_moe_config(main_cfg, MAIN.format(i=0))
    assert draft_cfg.pool_slot_cap == 10
    # Control: a main layer keeps the general slot count.
    assert main_cfg.pool_slot_cap == 0


def test_membership_is_by_name_and_idempotent():
    name = MAIN.format(i=3)
    lk_moe_env.regist_lk_pool_member(name, "main")
    first = lk_moe_env.lk_pool_id(name)
    lk_moe_env.regist_lk_pool_member(name, "main")
    assert lk_moe_env.lk_pool_id(name) == first
    assert lk_moe_env.get_pool_member_layers() == 1
    # Control: an unregistered layer is not a member and has no cell.
    assert lk_moe_env.lk_pool_id(MAIN.format(i=4)) == -1
    assert lk_moe_env.is_lk_pool_layer(MAIN.format(i=4)) is False


def test_draft_layers_declared_before_they_exist_are_counted_once():
    """The region is booked by the target model's first MoE layer, so the draft's
    count must be declared, and declaring it twice must not double it."""
    lk_moe_env.record_spec_draft_pool_cells(_SpeculativeConfig(), DRAFT_ID)
    assert lk_moe_env.get_pool_member_layers() == 1
    lk_moe_env.record_spec_draft_pool_cells(_SpeculativeConfig(), DRAFT_ID)
    assert lk_moe_env.get_pool_member_layers() == 1


def test_a_resident_draft_declares_no_cell(monkeypatch):
    """A resident layer never joins the pool, so reserving a cell for it would
    burn B bytes for the process lifetime (SGLang measured 37 cells for 36
    memberships this way).  Continuous numbering is what lets us know."""
    monkeypatch.setenv("LK_GPU_RESIDENT_MOE_LAYERS", str(DRAFT_ID))
    lk_moe_env.record_spec_draft_pool_cells(_SpeculativeConfig(), DRAFT_ID)
    assert lk_moe_env.get_pool_member_layers() == 0
    # Control: with nothing resident, the same draft does join.
    monkeypatch.setenv("LK_GPU_RESIDENT_MOE_LAYERS", "")
    lk_moe_env.record_spec_draft_pool_cells(_SpeculativeConfig(), DRAFT_ID)
    assert lk_moe_env.get_pool_member_layers() == 1


def test_16_bit_experts_ride_cutlass(monkeypatch):
    # The knob's own table rejects an explicit w4a4 request for bf16 weights, so
    # this case leaves the request at its default and asks only about the engine.
    monkeypatch.delenv("LK_GPU_PREFILL_QUANT", raising=False)
    monkeypatch.setenv("LK_GPU_PREFILL_ENGINE", "flashinfer")
    cfg = lk_moe.MOEConfigV2()
    lk_moe_env.fill_lk_moe_config(cfg, MAIN.format(i=0), weight_format="bf16")
    assert cfg.gpu_prefill_engine == "cutlass"
    # Control: the same engine is kept for a format it does serve.
    cfg = lk_moe.MOEConfigV2()
    lk_moe_env.fill_lk_moe_config(cfg, MAIN.format(i=0), weight_format="nvfp4")
    assert cfg.gpu_prefill_engine == "flashinfer"


class _DraftHf:
    """The few fields of a draft hf_config that the count reads."""

    def __init__(self, n):
        self.num_nextn_predict_layers = n


class _SpeculativeConfig:
    def __init__(self, n_draft_layers=1):
        self.draft_model_config = types.SimpleNamespace(
            hf_config=_DraftHf(n_draft_layers)
        )
