# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A retired knob name is renamed, never re-read.

The names this stack reads used to be spelled ``LVLLM_*``; they are now the
``LK_*`` names the leaf declares. One table performs that rename at import, and
vllm/envs.py kept its own copies of the rule -- accessors that read the new name
and fall back to the old one. Two precedence rules for the same knob means a
recipe can arm one while the reader follows the other, and these copies armed
nothing at all: every lk_moe reader goes through the leaf.

So the table is the only place a retired name is handled, it points at knobs that
exist, and neither the tree nor a live launch recipe reads an old name.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

import vllm
from vllm.utils import lk_moe_env

LEAF = Path(vllm.__file__).parent / "utils" / "lk_moe_env.py"
RECIPES = Path(vllm.__file__).parent.parent / "commands"

TABLE = lk_moe_env._LK_ENV_RENAMES


@pytest.fixture(autouse=True)
def _environment_restored():
    # ``migrate_lk_env_vars`` writes the new name into the process environment,
    # which monkeypatch never saw and so would leave armed for the next file.
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def _names(text: str) -> set[str]:
    """Every ``LVLLM_*`` identifier-shaped token in ``text``."""
    found, current = set(), ""
    for char in text + " ":
        if char.isalnum() or char == "_":
            current += char
        else:
            if current.startswith("LVLLM_"):
                found.add(current)
            current = ""
    return found


def _legacy_in_python(source: str) -> list[tuple[int, str]]:
    """Names a file reads: string literals and attribute names, not comments."""
    hits = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            names = _names(node.value)
        elif isinstance(node, ast.Attribute):
            names = _names(node.attr)
        else:
            continue
        hits += [(node.lineno, name) for name in sorted(names)]
    return hits


def _legacy_in_recipe(source: str) -> list[tuple[int, str]]:
    return [
        (lineno, name)
        for lineno, line in enumerate(source.splitlines(), 1)
        for name in sorted(_names(line))
    ]


def test_every_retired_name_reaches_a_knob_the_leaf_declares():
    assert TABLE, "the rename table is empty, so old recipes arm nothing"
    for legacy, current in TABLE.items():
        assert legacy.startswith("LVLLM_"), legacy
        assert current.startswith("LK_"), (
            f"{legacy} renames to {current}, which is not a lk_moe knob name")
        assert hasattr(lk_moe_env.envs, current), (
            f"{legacy} renames to {current}, which the leaf does not declare: a "
            "recipe setting it would arm nothing")
    assert len(set(TABLE.values())) == len(TABLE), (
        "two retired names land on one knob, so table order decides the value")


def test_a_retired_name_moves_its_value(monkeypatch):
    for legacy, current in TABLE.items():
        monkeypatch.delenv(current, raising=False)
        monkeypatch.delenv(legacy, raising=False)
        monkeypatch.setenv(legacy, "1")
        lk_moe_env.migrate_lk_env_vars()
        assert legacy not in os.environ, (
            f"{legacy} survived the rename, so a reader that asks the old name "
            "and one that asks the new one see different recipes")
        assert os.environ.get(current) == "1", f"{legacy} did not reach {current}"


def test_the_current_name_wins_when_both_are_set(monkeypatch):
    monkeypatch.setenv("LK_MOE_HYBRID_ENABLED", "0")
    monkeypatch.setenv("LVLLM_MOE_NUMA_ENABLED", "1")
    lk_moe_env.migrate_lk_env_vars()
    assert lk_moe_env.envs.LK_MOE_HYBRID_ENABLED.get() is False, (
        "the retired name overwrote the name a recipe states today")
    # Control: on its own the retired name still arms the knob.
    monkeypatch.delenv("LK_MOE_HYBRID_ENABLED")
    monkeypatch.setenv("LVLLM_MOE_NUMA_ENABLED", "1")
    lk_moe_env.migrate_lk_env_vars()
    assert lk_moe_env.envs.LK_MOE_HYBRID_ENABLED.get() is True


def test_no_production_code_reads_a_retired_name():
    offenders = []
    for path in sorted(Path(vllm.__file__).parent.rglob("*.py")):
        text = path.read_text(errors="replace")
        if "LVLLM_" not in text:
            continue
        if path.stem == "lk_moe_env":
            continue
        offenders += [(path, lineno, name)
                      for lineno, name in _legacy_in_python(text)]
    assert not offenders, (
        "a retired name is handled outside the rename table, where it arms "
        "nothing: " + "; ".join(f"{p.name}:{l} {n}" for p, l, n in offenders))


def test_the_rename_table_is_the_only_file_allowed_to_name_them():
    # Control for the scan above: the leaf itself must be recognized, and a decoy
    # -- a reader and a name the table never heard of -- must not be.
    assert "LVLLM_" in LEAF.read_text()
    decoy = (
        "import os\n"
        "# a comment naming LVLLM_MOE_NUMA_ENABLED is not a read\n"
        'value = os.environ.get("LVLLM_MOE_NUMA_ENABLED", "0")\n'
        'window = os.environ.get("LVLLM_GPU_PREFETCH_WINDOW", "0")\n'
    )
    hits = _legacy_in_python(decoy)
    assert sorted(name for _l, name in hits) == [
        "LVLLM_GPU_PREFETCH_WINDOW", "LVLLM_MOE_NUMA_ENABLED"], (
        f"the scan reports {hits}, so a retired name could hide in it")


@pytest.mark.skipif(not RECIPES.is_dir(), reason="launch recipes are not installed")
def test_no_launch_recipe_exports_a_name_nothing_renames():
    offenders = []
    for path in sorted(RECIPES.glob("*.sh")):
        offenders += [(path, lineno, name)
                      for lineno, name in _legacy_in_recipe(path.read_text())]
    assert not offenders, (
        "a live recipe exports a retired name: "
        + "; ".join(f"{p.name}:{l} {n}" for p, l, n in offenders))


@pytest.mark.skipif(not RECIPES.is_dir(), reason="launch recipes are not installed")
def test_the_recipe_scan_reports_a_recipe_that_still_exports_one():
    # Control for the case above, over a real recipe's own shape.
    hits = _legacy_in_recipe(
        "#!/bin/bash\nLK_MOE_HYBRID_ENABLED=1 \\\nLVLLM_MOE_NUMA_ENABLED=1 \\\n")
    assert [name for _l, name in hits] == ["LVLLM_MOE_NUMA_ENABLED"], (
        f"the scan reports {hits}, so a recipe could hide a retired name")
