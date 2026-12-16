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
# dsv4.1-flash dspark: the draft continues the main numbering (main 0..39).
DSPARK_DRAFT = "model.layers.{i}.ffn.experts"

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
        dict(lk_moe_env._resolved_model_types),
    )
    lk_moe_env._pool_main_layers.clear()
    lk_moe_env._pool_draft_layers.clear()
    lk_moe_env._pool_ids.clear()
    lk_moe_env._spec_draft_moe_layers = 0
    lk_moe_env._resolved_model_types.clear()
    yield
    lk_moe_env._pool_main_layers[:] = saved[0]
    lk_moe_env._pool_draft_layers[:] = saved[1]
    lk_moe_env._pool_ids.clear()
    lk_moe_env._pool_ids.update(saved[2])
    lk_moe_env._spec_draft_moe_layers = saved[3]
    lk_moe_env._resolved_model_types.clear()
    lk_moe_env._resolved_model_types.update(saved[4])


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


def test_the_moe_methods_lvllm_calls_exist_on_the_installed_build():
    """The cfg fields are half the contract: every attribute lvllm reaches
    through ``self.lk_moe`` has to exist on the wheel too.

    This is the half that 2.9.0 broke silently -- it renamed
    ``pool_gpu_report``/``pool_gpu_live`` to ``set_gpu_decode_live``/
    ``gpu_decode_live``, and the names compile into the module, so the first
    pool layer built raised AttributeError and every lk_moe layer in the boot
    came up uninitialised.  Reading the source (rather than a list) means the
    check cannot rot when a call site is added.
    """
    import importlib.util
    import pathlib
    import re

    root = pathlib.Path(lk_moe_env.__file__).parent.parent
    # "self.lk_moe.X" is the MOE object; a bare "lk_moe.X" is the package (a
    # module-level helper or a submodule).  They are different surfaces.
    site = re.compile(r"(self\.)?lk_moe\.([a-z_0-9]+)")
    on_object, on_package = set(), set()
    for part in ("model_executor", "utils", "v1"):
        for py in (root / part).rglob("*.py"):
            for m in site.finditer(py.read_text(encoding="utf-8", errors="replace")):
                (on_object if m.group(1) else on_package).add(m.group(2))
    missing = sorted(a for a in on_object if not hasattr(lk_moe.MOE_NVFP4, a))
    assert not missing, (
        f"lvllm calls self.lk_moe.{missing[0]} but lk_moe {lk_moe.__version__} has"
        " no such member (renamed or removed?)"
    )
    gap = sorted(
        a for a in on_package
        if not hasattr(lk_moe, a) and importlib.util.find_spec(f"lk_moe.{a}") is None
    )
    assert not gap, f"lvllm imports lk_moe.{gap[0]}, which the package does not have"
    # Control: the retired spellings must be gone.  If one were still present the
    # loop above would only be proving the wheel is old.
    for retired in ("pool_gpu_report", "pool_gpu_live", "gpu_prefill"):
        assert not hasattr(lk_moe.MOE_NVFP4, retired), f"{retired} is back"


class _NestedDraftHf:
    """qwen4_exp's real shape: the geometry sits under text_config, and the MTP
    block is either a sub-config or a plain dict, so hf_config itself has neither
    field the simple case reads."""

    def __init__(self, where="text", as_dict=False, layers=1):
        mtp = {"num_hidden_layers": layers} if as_dict else _DraftHf_mtp(layers)
        text = types.SimpleNamespace(
            num_hidden_layers=48,
            mtp_num_hidden_layers=layers if where in ("text", "both") else None,
            mtp=mtp,
        )
        if where == "text_dict" or (where == "both" and as_dict):
            text.mtp_num_hidden_layers = None
        self.text_config = text


class _DraftHf_mtp:
    def __init__(self, layers):
        self.num_hidden_layers = layers


def _spec_with_draft(hf):
    return types.SimpleNamespace(
        method="mtp",
        draft_model_config=types.SimpleNamespace(
            hf_config=hf, hf_text_config=getattr(hf, "text_config", hf)
        ),
    )


@pytest.mark.parametrize(
    "where,as_dict",
    [("text", False), ("mtp", False), ("mtp", True)],
    ids=["text_config_field", "mtp_subconfig_object", "mtp_subconfig_dict"],
)
def test_the_draft_count_reads_every_place_the_real_configs_hide_it(
    where, as_dict
):
    """hf_config alone is not enough: a multimodal-style checkpoint keeps the
    text geometry -- and with it the MTP block -- under text_config.  Reading the
    wrong level reports "no draft layers" and books a region one cell short,
    which lk_moe then rejects at the draft's registration."""
    hf = _NestedDraftHf("both" if where == "text" else where, as_dict)
    lk_moe_env.record_spec_draft_pool_cells(_spec_with_draft(hf), DRAFT_ID)
    assert lk_moe_env.get_pool_member_layers() == 1


def test_a_draft_with_no_mtp_fields_declares_nothing(monkeypatch):
    """Control for the case above, and the reason the count must not fall back to
    num_hidden_layers: here the draft shares the TARGET's config, whose 48 layers
    are the main stack.  Counting them would book 48 extra cells."""
    hf = types.SimpleNamespace(num_hidden_layers=48)
    lk_moe_env.record_spec_draft_pool_cells(_spec_with_draft(hf), DRAFT_ID)
    assert lk_moe_env.get_pool_member_layers() == 0


def test_a_dspark_draft_books_one_cell_per_target_layer_it_reads():
    """dspark's depth is `dspark_target_layer_ids`, not the `num_nextn_predict_layers`
    the same checkpoint still carries: booking 1 instead of 3 sizes the region two
    cells short and lands as "pool index 44 outside [0,44)" at the draft's
    registration."""
    hf = types.SimpleNamespace(
        num_hidden_layers=43,
        num_nextn_predict_layers=1,
        dspark_target_layer_ids=[40, 41, 42],
    )
    spec = types.SimpleNamespace(
        method="dspark",
        draft_model_config=types.SimpleNamespace(hf_config=hf, hf_text_config=hf),
    )
    lk_moe_env.record_spec_draft_pool_cells(spec, 43)
    assert lk_moe_env.get_pool_member_layers() == 3


def test_the_census_covers_every_id_any_layer_can_claim():
    """The invariant the boot violated, stated once: the cell count must be
    greater than the largest id any layer is handed.  The region is sized when
    the target model's first MoE layer is built, so this holds only if the draft
    was declared -- not when it registers."""
    for i in range(DRAFT_ID):
        lk_moe_env.regist_lk_pool_member(MAIN.format(i=i), "main")
    assert lk_moe_env.get_pool_member_layers() == DRAFT_ID
    lk_moe_env.record_spec_draft_pool_cells(_SpeculativeConfig(), DRAFT_ID)
    draft = DRAFT.format(i=DRAFT_ID)
    lk_moe_env.regist_lk_pool_member(draft, "mtp")
    claimed = max(lk_moe_env.lk_pool_id(n) for n in lk_moe_env._pool_ids)
    assert lk_moe_env.get_pool_member_layers() > claimed


def test_a_dspark_draft_continuing_the_main_numbering_is_a_draft():
    """dsv4.1-flash names its three draft layers model.layers.40..42, so the
    name alone reads "main" and the boot booked them as main members.  Mimic
    the build path: the role is resolved while the head's build tag is live."""
    from vllm.compilation.backends import set_model_tag

    for i in range(40):
        lk_moe_env.regist_lk_pool_member(MAIN.format(i=i), "main")
    with set_model_tag("dspark_head"):
        built = [
            lk_moe_env.get_model_type_from_layer_name(DSPARK_DRAFT.format(i=40 + j))
            for j in range(3)
        ]
    for j, model_type in enumerate(built):
        lk_moe_env.regist_lk_pool_member(DSPARK_DRAFT.format(i=40 + j), model_type)
    assert built == ["dspark"] * 3
    assert len(lk_moe_env._pool_main_layers) == 40
    assert len(lk_moe_env._pool_draft_layers) == 3
    # The weight path asks after the tag is gone and must get the build answer
    # back; a fresh name-only read would make is_draft False again.
    cfg = lk_moe.MOEConfigV2()
    lk_moe_env.fill_lk_moe_config(cfg, DSPARK_DRAFT.format(i=41))
    assert cfg.is_draft is True and cfg.pool_cache is True
    assert cfg.pool_member_layers == 43
    # Control: the tag confers draft status, not the name shape -- the same
    # name pattern read without a head build still resolves main.
    assert (
        lk_moe_env.get_model_type_from_layer_name(DSPARK_DRAFT.format(i=17))
        == "main"
    )
