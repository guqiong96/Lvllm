# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The group chunk width is lk_moe's CPU loop bound, so its margin has one home.

cfg.group_max_len is not a capacity -- lk_moe's CPU group path walks the rows in
chunks of it (moe_v2_impl.hpp: fwd_len = min(group_max_len, remaining)). Both
branches of the lvllm answer add the same margin, and a second literal there
could drift from the first without any call going wrong until a boot does.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm.model_executor.layers.fused_moe import routed_experts as RE

SOURCE = Path(RE.__file__)
MARGIN = RE.GROUP_CHUNK_MARGIN_ROWS


def size(
    monkeypatch, width: int, *, tier: bool, min_batch: int = 1024
) -> int:
    monkeypatch.setattr(RE, "is_lk_moe_use_gpu_prefill", lambda: tier)
    monkeypatch.setattr(RE, "get_gpu_prefill_min_batch_size", lambda: min_batch)
    return RE.RoutedExperts.get_max_num_group_batch_size(
        SimpleNamespace(max_num_batched_tokens=width)
    )


@pytest.mark.parametrize(
    "tier,width,min_batch,want",
    [
        (True, 8192, 1024, 1024 + MARGIN),
        (True, 512, 1024, 512 + MARGIN),
        (False, 8192, 1024, 4096 + MARGIN),
        (False, 2048, 1024, 2048 + MARGIN),
        (False, 0, 1024, MARGIN),
    ],
)
def test_the_chunk_width_table(monkeypatch, tier, width, min_batch, want):
    got = size(monkeypatch, width, tier=tier, min_batch=min_batch)
    assert got == want
    assert got > 0, "a chunk width of zero would spin the group loop forever"


def test_the_tier_on_chunk_fits_the_largest_cpu_side_call(monkeypatch):
    # With the tier on, CPU calls are the rows under min_batch, capped by the
    # scheduler width: the chunk must exceed both.
    for width, min_batch in [(8192, 1024), (512, 1024), (4096, 2048)]:
        rows = min(width, min_batch - 1)
        assert size(monkeypatch, width, tier=True, min_batch=min_batch) > rows
    # Control: a margin of -1 is the one setting that breaks the fit, and the
    # strict inequality above is what notices it.
    monkeypatch.setattr(RE, "GROUP_CHUNK_MARGIN_ROWS", -1)
    assert size(monkeypatch, 8192, tier=True) == min(8192, 1024 - 1)


def _function(name: str, source: str | None = None) -> ast.FunctionDef:
    tree = ast.parse(SOURCE.read_text() if source is None else source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} is not in the module any more")


def _margin_literals(function: ast.FunctionDef) -> list[int]:
    return [
        n.value
        for n in ast.walk(function)
        if isinstance(n, ast.Constant)
        and isinstance(n.value, int)
        and n.value == RE.GROUP_CHUNK_MARGIN_ROWS
    ]


def test_the_margin_is_written_once_in_the_function():
    literals = _margin_literals(_function("get_max_num_group_batch_size"))
    assert not literals, (
        f"the margin is spelled as a literal {literals} here; both branches "
        "must add the one named constant")


def test_the_scan_notices_two_literals_when_they_return():
    # Control for the case above: the scanner flags the shape it forbids.
    decoy = _function(
        "get_max_num_group_batch_size",
        source=(
            "def get_max_num_group_batch_size(self):\n"
            "    if tier():\n"
            "        return min(w(), min_batch()) + 128\n"
            "    return min(4096, w()) + 128\n"
        ),
    )
    assert _margin_literals(decoy) == [128, 128], (
        "the scanner passed over exactly the duplication it exists to catch")
