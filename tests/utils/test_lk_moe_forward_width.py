# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The width of one forward has one home: ``get_forward_token_width``.

A super-chunk step carries ``LK_GPU_PREFILL_SUB_M`` tokens while the scheduler
still reports its own, smaller chunk, so every token-axis buffer is sized at the
wider of the two. That max used to be written where each buffer was allocated,
and the copies drifted: one component looped its temporaries at
``max_num_batched_tokens`` while the runner walked 32768-row slices, which is how
a 135k-token prefill died inside the draft's gather. Four of those copies were
still in the tree after the function existed, two of them with a comment naming
the site they duplicated as the real rule.

So this gate is about the number of derivations, not their value:

* the max is written once, in the leaf, and nowhere else in the tree;
* the leaf widens a width and never narrows it;
* the CAP it widens by is read live, so a buffer allocated at model-construction
  time gets the same answer as one allocated at the first forward;
* with the tier off the CAP is 0, which is the whole feature being off.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import vllm
from vllm.utils import lk_moe_env

LEAF = Path(vllm.__file__).parent / "utils" / "lk_moe_env.py"

# A width expression is a max() that reaches for the super-chunk, whether through
# the accessor, straight at the knob, or at a variable that read the knob.
MARKERS = ("get_super_chunk_size", "LK_GPU_PREFILL_SUB_M", "sub_m")


def _width_expressions(source: str, name: str) -> list[tuple[str, int, str]]:
    """Every ``max(...)`` in ``source`` that widens by the super-chunk itself."""
    tree = ast.parse(source, filename=name)
    found = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "max"):
            continue
        body = ast.dump(node)
        if any(marker in body for marker in MARKERS):
            found.append((name, node.lineno, ast.unparse(node)[:80]))
    return found


def _tree_expressions() -> list[tuple[str, int, str]]:
    root = Path(vllm.__file__).parent
    found = []
    for path in sorted(root.rglob("*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        if not any(marker in text for marker in MARKERS):
            continue
        found.extend(_width_expressions(text, str(path)))
    return found


@pytest.fixture
def tier(monkeypatch):
    """Arm the tier the way a recipe does, and hand the knobs back."""
    def arm(sub_m: str, *, master: str = "1", min_tokens: str = "1024"):
        monkeypatch.setenv("LK_MOE_HYBRID_ENABLED", master)
        monkeypatch.setenv("LK_GPU_PREFILL_MIN_TOKENS", min_tokens)
        monkeypatch.setenv("LK_GPU_PREFILL_SUB_M", sub_m)
    return arm


def test_the_width_of_one_forward_is_derived_in_one_place():
    elsewhere = [hit for hit in _tree_expressions()
                 if Path(hit[0]).resolve() != LEAF.resolve()]
    assert not elsewhere, (
        "the forward width is derived outside the leaf, so this site can "
        "disagree with the scheduler: "
        + "; ".join(f"{f}:{l} {expr}" for f, l, expr in elsewhere))
    # Control: the leaf really does hold the one expression the scan looks for.
    assert len(_width_expressions(LEAF.read_text(), str(LEAF))) == 1


def test_the_reader_finds_a_width_written_by_hand():
    # Control for the scan above: a decoy it must report, in the two shapes the
    # tree has used -- through the accessor and straight at the knob.
    decoy = "\n".join([
        "from vllm.utils.lk_moe_env import get_super_chunk_size",
        "def buffer_rows(inner):",
        "    return max(inner, get_super_chunk_size())",
        "def other_rows(inner, envs):",
        "    return max(inner, envs.LK_GPU_PREFILL_SUB_M.get())",
        "def untouched(inner):",
        "    return max(inner, 64)",
    ])
    hits = _width_expressions(decoy, "decoy.py")
    assert [line for _f, line, _e in hits] == [3, 5], (
        f"the scan reports {hits}, so a hand-written width could hide from it")


@pytest.mark.parametrize(
    "sub_m,inner,want",
    [
        ("0", 1024, 1024),
        ("512", 1024, 1024),
        ("8192", 1024, 8192),
        ("32768", 32768, 32768),
        ("32768", 0, 32768),
        ("32768", None, 32768),
    ],
)
def test_the_width_is_widened_and_never_narrowed(tier, sub_m, inner, want):
    tier(sub_m)
    assert lk_moe_env.get_forward_token_width(inner) == want


def test_the_super_chunk_size_is_read_live(tier):
    # What a buffer sized at model-construction time depends on: the CAP comes
    # from the environment at the moment of the call, never from an earlier snapshot.
    tier("1024")
    assert lk_moe_env.get_super_chunk_size() == 1024
    tier("32768")
    assert lk_moe_env.get_super_chunk_size() == 32768


def test_the_width_follows_the_tier_not_the_knob_alone(tier):
    tier("32768", master="0")
    assert lk_moe_env.get_forward_token_width(1024) == 1024, (
        "a knob alone widened the forward past the scheduler with the master "
        "switch off")
    tier("32768", min_tokens="0")
    assert lk_moe_env.get_forward_token_width(1024) == 1024, (
        "a knob alone widened the forward with the GPU-prefill tier off")
    # Control: armed, the same environment does widen.
    tier("32768")
    assert lk_moe_env.get_forward_token_width(1024) == 32768
