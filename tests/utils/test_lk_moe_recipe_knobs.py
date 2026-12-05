# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline gate: every lk_moe knob a launch script sets is read by somebody.

A name no code reads is a silently ignored line in a launch script, so the
contract is a declared manifest: leaf-declared, native (the lk_moe library reads
it itself), or listed below as known-inert with a reason.
"""

import re
from pathlib import Path

import vllm
from vllm.utils import lk_moe_env

LK_NAME = re.compile(r"\b(?:LK|LVLLM)_[A-Z0-9_]+\b")

# Set by the two nvme recipes; read by nothing in lvllm or in lk_moe 2.9.3, while
# lk_moe's README spells the cache knob LK_ENGRAM_NVME_CACHE_MB.
KNOWN_INERT = {
    "LK_ENGRAM_NVME",
    "LK_NVME_DIRECT",
    "LK_NVME_CACHE_MB",
}


def repo_root() -> Path:
    return Path(vllm.__file__).parent.parent


def recipe_names() -> dict[str, list[str]]:
    # commands/legacy/ is exempt: those are records of past boots, not a way to
    # start something, and several of them still name retired spellings.
    found: dict[str, list[str]] = {}
    for script in sorted((repo_root() / "commands").glob("*.sh")):
        for name in set(LK_NAME.findall(script.read_text(errors="replace"))):
            found.setdefault(name, []).append(script.name)
    return found


def declared_names() -> set[str]:
    leaf = Path(lk_moe_env.__file__).read_text(errors="replace")
    return {n for n in (*dir(lk_moe_env.envs), *LK_NAME.findall(leaf))
            if n.startswith(("LK_", "LVLLM_"))}


def native_names() -> set[str]:
    """Names the installed lk_moe binaries read themselves (getenv literals)."""
    import lk_moe

    out: set[str] = set()
    for so in Path(lk_moe.__file__).parent.glob("*.so"):
        out.update(LK_NAME.findall(so.read_bytes().decode("latin-1")))
    assert out, f"no lk_moe binaries under {Path(lk_moe.__file__).parent}"
    return out


def test_every_knob_a_recipe_sets_reaches_somebody():
    unread = {
        name: scripts
        for name, scripts in recipe_names().items()
        if name not in declared_names()
        and name not in native_names()
        and name not in KNOWN_INERT
    }
    assert not unread, f"a recipe sets a knob nothing reads: {unread}"


def test_the_inert_list_names_only_names_nobody_reads():
    # Control: a listed name that IS now read somewhere must leave the list, or
    # the list becomes where future unread knobs get hidden.
    stale = {
        name
        for name in KNOWN_INERT
        if name in declared_names() or name in native_names()
    }
    assert not stale, f"these knobs are read again: {sorted(stale)}"
