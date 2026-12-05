# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The lk_moe switches are a chain, and one switch is never a size.

Every knob is read once, in ``vllm/utils/lk_moe_env.py``, and each derived
answer is the conjunction of the switch above it: the master owns everything,
the GPU-prefill tier is the master AND a batch gate, the cache half is the
master AND a row count. Two properties matter more than any single default:

* a knob must not be able to switch a feature on past its parent -- and must
  not be able to switch it off with a value that reads as off;
* the CACHE's size must not decide whether the PREFILL half runs. The two
  halves share an arena, so a cache of zero rows has to leave the prefill
  engine, and its memory, exactly where they were.

The cfg a layer hands the build is where both are finally visible, so the
chain is pinned twice: once on the predicates, once on ``fill_lk_moe_config``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm.utils import lk_moe_env

MASTER = "LK_MOE_HYBRID_ENABLED"
MIN_TOKENS = "LK_GPU_PREFILL_MIN_TOKENS"
SUB_M = "LK_GPU_PREFILL_SUB_M"
SLOTS = "LK_POOL_SLOTS"
MAIN = "language_model.model.layers.{i}.mlp.experts"

# Every predicate that answers for a cache-side knob.
CACHE_KNOBS = [
    ("LK_POOL_DECODE", lk_moe_env.is_lk_pool_decode_enabled),
    ("LK_POOL_DET_SPLIT", lk_moe_env.is_lk_pool_det_split_enabled),
    ("LK_POOL_SPLIT_PROBE", lk_moe_env.lk_pool_split_probe_enabled),
    ("LK_POOL_ROW_CONTRACT", lk_moe_env.is_lk_pool_row_contract_enabled),
    ("LK_POOL_PUBLISH_AGE", lk_moe_env.is_lk_pool_publish_age_enabled),
    ("LK_POOL_LANE_JOIN", lk_moe_env.is_lk_pool_lane_join_enabled),
    ("LK_POOL_STEP_LOG", lk_moe_env.is_lk_pool_step_log_enabled),
    ("LK_ROUTE_PROBE", lk_moe_env.lk_route_probe_enabled),
]


@pytest.fixture(autouse=True)
def _no_inherited_recipe(monkeypatch):
    for name in dir(lk_moe_env.envs):
        if name.startswith("LK_"):
            monkeypatch.delenv(name, raising=False)
    # disable_lk_moe_gpu_prefill() writes this, and it outranks the environment.
    monkeypatch.setattr(lk_moe_env, "_gpu_prefill_min_tokens_override", None)


def arm(monkeypatch, **knobs):
    for knob, value in knobs.items():
        monkeypatch.setenv(knob, value)


@pytest.fixture
def clean_registry():
    saved = dict(lk_moe_env._pool_ids)
    main = list(lk_moe_env._pool_main_layers)
    draft = list(lk_moe_env._pool_draft_layers)
    lk_moe_env._pool_ids.clear()
    lk_moe_env._pool_main_layers.clear()
    lk_moe_env._pool_draft_layers.clear()
    yield
    lk_moe_env._pool_ids.clear()
    lk_moe_env._pool_ids.update(saved)
    lk_moe_env._pool_main_layers[:] = main
    lk_moe_env._pool_draft_layers[:] = draft


def cfg_for(layer_name: str, weight_format: str = "nvfp4") -> SimpleNamespace:
    cfg = SimpleNamespace()
    lk_moe_env.fill_lk_moe_config(cfg, layer_name, weight_format=weight_format)
    return cfg


def test_the_master_switch_off_leaves_nothing_gated(monkeypatch):
    arm(monkeypatch, **{
        MASTER: "0",
        MIN_TOKENS: "1024",
        SUB_M: "32768",
        SLOTS: "64",
        "LK_POOL_DECODE": "1",
        "LK_POOL_DET_SPLIT": "1",
        "LK_POOL_SPLIT_PROBE": "1",
        "LK_POOL_ROW_CONTRACT": "1",
        "LK_POOL_PUBLISH_AGE": "1",
        "LK_POOL_LANE_JOIN": "1",
        "LK_POOL_STEP_LOG": "1",
        "LK_ROUTE_PROBE": "1",
    })
    assert not lk_moe_env.is_lk_moe_feature_enabled()
    assert not lk_moe_env.is_lk_gpu_prefill_enabled()
    assert lk_moe_env.get_super_chunk_size() == 0
    assert lk_moe_env.get_forward_token_width(1024) == 1024
    assert not lk_moe_env.is_lk_pool_enabled()
    for _knob, predicate in CACHE_KNOBS:
        assert not predicate(), f"{predicate.__name__} armed itself"
    # Off means upstream behaviour: every layer keeps its experts on the GPU.
    assert lk_moe_env.is_lk_moe_gpu_resident_layer(MAIN.format(i=0))
    assert lk_moe_env.is_lk_moe_gpu_resident_layer("mtp.layers.48.mlp.experts")

    # Control: the same environment with the master on does gate all of it.
    monkeypatch.setenv(MASTER, "1")
    assert lk_moe_env.is_lk_gpu_prefill_enabled()
    assert lk_moe_env.get_super_chunk_size() == 32768
    assert lk_moe_env.get_forward_token_width(1024) == 32768
    assert lk_moe_env.is_lk_pool_enabled()
    for _knob, predicate in CACHE_KNOBS:
        assert predicate(), f"{predicate.__name__} lost the master's value"
    assert not lk_moe_env.is_lk_moe_gpu_resident_layer(MAIN.format(i=0))


@pytest.mark.parametrize(
    "master,min_tokens,want",
    [
        ("1", "1024", True),
        ("1", "1", True),
        ("1", "0", False),
        ("1", "-1", False),
        ("0", "1024", False),
    ],
)
def test_the_gpu_prefill_tier_is_the_master_and_the_batch_gate(
    monkeypatch, master, min_tokens, want
):
    arm(monkeypatch, **{MASTER: master, MIN_TOKENS: min_tokens, SUB_M: "8192"})
    assert lk_moe_env.is_lk_gpu_prefill_enabled() is want
    assert (lk_moe_env.get_super_chunk_size() > 0) is want


def test_the_cache_size_never_gates_the_prefill_tier(monkeypatch, clean_registry):
    arm(monkeypatch, **{MASTER: "1", MIN_TOKENS: "1024", SUB_M: "32768", SLOTS: "0"})
    assert not lk_moe_env.is_lk_pool_enabled(), "no rows is not a cache"
    assert not lk_moe_env.is_lk_pool_decode_enabled(), (
        "with no rows the GPU decode half must follow the cache, not itself")
    assert lk_moe_env.is_lk_gpu_prefill_enabled(), (
        "the cache's row count decided whether the prefill tier runs")
    assert lk_moe_env.get_forward_token_width(1024) == 32768

    layer = MAIN.format(i=3)
    cfg = cfg_for(layer)
    assert cfg.gpu_prefill_engine == lk_moe_env.get_gpu_prefill_engine(), (
        "a cache of zero rows cost the layer its prefill engine")
    assert cfg.prefill_min_tokens == 1024
    assert cfg.pool_cache is False and cfg.pool_slots == 0

    # Control: the cfg distinguishes the halves in both directions -- with the
    # tier off and rows present, the cache half is on and the engine is off.
    arm(monkeypatch, **{MASTER: "1", MIN_TOKENS: "0", SUB_M: "32768", SLOTS: "64"})
    lk_moe_env.regist_lk_pool_member(layer, "main")
    cfg = cfg_for(layer)
    assert cfg.gpu_prefill_engine == "" and cfg.pool_cache is True
    assert cfg.pool_slots == 64


@pytest.mark.parametrize("value", ["0", "-5", "3", "64"])
def test_the_expert_pool_window_cannot_be_closed_by_a_perf_knob(
    monkeypatch, value
):
    arm(monkeypatch, **{MASTER: "1", SLOTS: "64", "LK_POOL_WINDOW": value})
    rows = lk_moe_env.get_pool_window()
    assert rows >= 8, f"LK_POOL_WINDOW={value} closed the pump window to {rows}"
    assert rows == max(8, int(value))


def test_a_cache_knob_says_off_in_the_way_the_leaf_parses(monkeypatch):
    # The knob that follows the cache by default has to be sayable on its own,
    # in both directions, without reaching past the master.
    arm(monkeypatch, **{MASTER: "1", SLOTS: "64"})
    assert lk_moe_env.is_lk_pool_decode_enabled()
    monkeypatch.setenv("LK_POOL_DECODE", "0")
    assert not lk_moe_env.is_lk_pool_decode_enabled(), (
        "LK_POOL_DECODE=0 was read as a value, not as off")
    monkeypatch.setenv("LK_POOL_DECODE", "1")
    assert lk_moe_env.is_lk_pool_decode_enabled()
    monkeypatch.setenv("LK_POOL_DECODE", "maybe")
    with pytest.raises(ValueError):
        lk_moe_env.is_lk_pool_decode_enabled()
    monkeypatch.setenv(MASTER, "0")
    monkeypatch.setenv("LK_POOL_DECODE", "1")
    assert not lk_moe_env.is_lk_pool_decode_enabled()


def test_the_gpu_half_needs_the_layer_to_be_a_member(monkeypatch, clean_registry):
    # cfg.pool_decode is what the build acts on: the knob alone must not put a
    # layer on the GPU half, membership has to agree.
    arm(monkeypatch, **{MASTER: "1", SLOTS: "64", "LK_POOL_DECODE": "1"})
    layer = MAIN.format(i=5)
    cfg = cfg_for(layer)
    assert cfg.pool_layer_id == -1 and cfg.pool_cache is False
    assert cfg.pool_decode is False, (
        "a knob put a non-member on the GPU decode half")

    # Control: the same environment with the layer registered.
    lk_moe_env.regist_lk_pool_member(layer, "main")
    cfg = cfg_for(layer)
    assert cfg.pool_layer_id >= 0 and cfg.pool_cache is True
    assert cfg.pool_decode is True


def test_the_route_probe_is_the_one_cache_knob_the_rows_gate(monkeypatch):
    arm(monkeypatch, **{MASTER: "1", SLOTS: "0", "LK_ROUTE_PROBE": "1",
                        "LK_POOL_DET_SPLIT": "1"})
    assert not lk_moe_env.lk_route_probe_enabled(), (
        "the probe asks the build about rows the cache does not have")
    # Control: rows present, the same knob reads on.
    monkeypatch.setenv(SLOTS, "16")
    assert lk_moe_env.lk_route_probe_enabled()


def test_the_switches_the_leaf_declares_are_the_only_names_read(monkeypatch):
    # A knob read through os.environ outside this file is a second parse of a
    # name with no declaration, no default and no doc.
    import ast
    from pathlib import Path

    import vllm

    declared = {n for n in dir(lk_moe_env.envs) if n.startswith("LK_")}
    assert declared, "the leaf declares no knobs, so the scan below is vacuous"
    leaf = Path(vllm.__file__).parent / "utils" / "lk_moe_env.py"
    offenders = []
    for path in sorted(Path(vllm.__file__).parent.rglob("*.py")):
        if path.name == "lk_moe_env.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(errors="replace"))):
            name = None
            if isinstance(node, ast.Attribute) and node.attr.startswith("LK_"):
                name = node.attr
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                name = node.value if node.value.startswith("LK_") else None
            if name in declared:
                offenders.append(f"{path.name}:{node.lineno} {name}")
    assert not offenders, "a declared knob is parsed outside the leaf: " + "; ".join(
        offenders)


def leaf_accessor_names() -> set[str]:
    """Every predicate/reader the leaf defines over its declared knobs."""
    import ast
    from pathlib import Path

    import vllm

    leaf = Path(vllm.__file__).parent / "utils" / "lk_moe_env.py"
    tree = ast.parse(leaf.read_text())
    declared = {n for n in dir(lk_moe_env.envs) if n.startswith("LK_")}
    names = set()
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        read_names = {
            n.attr for n in ast.walk(node)
            if isinstance(n, ast.Attribute) and n.attr in declared
        }
        called = {
            getattr(n.func, "id", "") for n in ast.walk(node)
            if isinstance(n, ast.Call)
        }
        if read_names or called & {"get_lk_moe_config"}:
            names.add(node.name)
    return names


def test_no_file_calls_a_leaf_accessor_without_importing_it():
    # An accessor call without an import is a boot crash no forward-path gate
    # can see, and the knob-name scan is blind to it: the name never appears.
    import ast
    from pathlib import Path

    import vllm

    accessors = leaf_accessor_names()
    assert "is_sync_stages" in accessors, (
        "the accessor inventory stopped seeing is_sync_stages; the case below "
        "is scanning a smaller set than it claims")
    root = Path(vllm.__file__).parent
    offenders = []
    for path in sorted(root.rglob("*.py")):
        if path.name == "lk_moe_env.py":
            continue
        tree = ast.parse(path.read_text(errors="replace"))
        imported = set()
        defined = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported.update(a.name for a in node.names)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defined.add(node.name)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in accessors
                and node.func.id not in imported
                and node.func.id not in defined
            ):
                offenders.append(f"{path.name}:{node.lineno} {node.func.id}")
    assert not offenders, (
        "a leaf accessor is called where it is not imported (NameError on the "
        f"first forward that gets there): {offenders}")


def test_the_accessor_import_scan_is_not_vacuous():
    # Control for the case above: a file calling is_sync_stages() without
    # importing it must be reported.
    import ast
    from pathlib import Path

    import vllm

    root = Path(vllm.__file__).parent
    decoy = root / "_accessor_decoy.py"
    decoy.write_text("def mark():\n    return is_sync_stages()\n")
    accessors = leaf_accessor_names()
    try:
        offenders = []
        for path in sorted(root.rglob("*.py")):
            if path.name == "lk_moe_env.py":
                continue
            tree = ast.parse(path.read_text(errors="replace"))
            imported = {
                a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                for a in n.names
            }
            defined = {
                n.name for n in ast.walk(tree)
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            offenders += [
                f"{path.name}:{n.lineno} {n.func.id}"
                for n in ast.walk(tree)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id in accessors
                and n.func.id not in imported
                and n.func.id not in defined
            ]
        assert any("_accessor_decoy.py" in o for o in offenders), (
            f"the scan walked past the decoy; offenders: {offenders}")
    finally:
        decoy.unlink()
