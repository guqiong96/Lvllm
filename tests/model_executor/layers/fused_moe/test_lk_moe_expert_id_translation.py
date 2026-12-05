# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One address translation, and the two guards answer disjoint questions.

The lk path turns global expert ids into local ones in exactly one function
(moe_runner passes local_topk_ids to both tiers). The mask answers every
negative id (pad slots become -1); the clamp's only real job is ids past the
map's end, which it sends to the map's LAST entry instead of raising. Both
failures -- a pad routed to a real expert, or an answer silently moved to a
second function -- print nothing. Same expression as SGLang's
global_to_local_expert_ids by design.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe import routed_experts as RE

SOURCE = Path(RE.__file__)

# Global id -> local id. Every owned entry is a REAL expert, so any pad slot
# that lands on any of them is visible; an unowned entry answers -1 already.
OWNED_MAP = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
PARTIAL_MAP = torch.tensor([0, -1, 2, -1], dtype=torch.int32)


def translate(expert_map: torch.Tensor, ids: list[int]) -> torch.Tensor:
    layer = SimpleNamespace(_expert_map=expert_map)
    return RE.RoutedExperts.global_to_local_expert_ids(
        layer, torch.tensor(ids, dtype=torch.int64)
    )


def test_valid_ids_take_the_maps_answers():
    out = translate(OWNED_MAP, [0, 1, 2, 3, 3, 0])
    assert out.tolist() == [0, 1, 2, 3, 3, 0]
    out = translate(PARTIAL_MAP, [0, 1, 2, 3])
    assert out.tolist() == [0, -1, 2, -1], (
        "an unowned global id must stay unowned, not borrow a local id")


@pytest.mark.parametrize("length", [1, 3])
def test_pad_slots_answer_no_expert(length: int) -> None:
    # -1 is how vLLM marks a pad/unrouted slot. Without the mask the clamp
    # turns it into map[0], a real expert: the mask is what answers negatives.
    ids = [-1] * length
    assert translate(OWNED_MAP, ids).tolist() == [-1] * length


def test_an_id_past_the_map_is_answered_with_the_last_entry_not_a_fault():
    # The clamp's only job the mask does not already do: clamping or faulting
    # is an open choice, but it must not change quietly (no clamp => IndexError).
    assert translate(OWNED_MAP, [len(OWNED_MAP), len(OWNED_MAP) + 7]).tolist() == [3, 3]


def test_the_two_kinds_of_no_expert_can_share_one_call():
    out = translate(OWNED_MAP, [-1, 2, -1])
    assert out.tolist() == [-1, 2, -1]


def test_shape_and_dtype_come_from_the_map_and_the_input():
    out = translate(OWNED_MAP, [2, -1, 0, 1])
    assert out.shape == (4,)
    assert out.dtype == OWNED_MAP.dtype, (
        "the map's dtype is the one every lk driver sees; a translation that "
        "changes it silently feeds the drivers two kinds of ids")


def _map_indexing_functions(source: str) -> dict[str, int]:
    """function name -> lines where the map buffer (or its local alias) is indexed."""
    tree = ast.parse(source)
    found: dict[str, int] = {}
    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        aliases = {"_expert_map"}
        hits = 0
        for node in ast.walk(fn):
            base = node.value if isinstance(node, ast.Assign) else None
            if isinstance(base, ast.Call) and isinstance(
                base.func, ast.Attribute
            ) and base.func.attr == "to":
                base = base.func.value  # self._expert_map.to(device)
            if isinstance(base, ast.Attribute) and base.attr == "_expert_map":
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        aliases.add(target.id)
            if isinstance(node, ast.Subscript) and (
                (isinstance(node.value, ast.Name) and node.value.id in aliases)
                or (isinstance(node.value, ast.Attribute)
                    and node.value.attr == "_expert_map")
            ):
                hits += 1
        if hits or aliases != {"_expert_map"}:
            found[fn.name] = hits
    return found


def test_the_translation_has_one_home():
    scan = _map_indexing_functions(SOURCE.read_text())
    users = {name: hits for name, hits in scan.items() if hits}
    assert users == {"global_to_local_expert_ids": 1}, (
        "global->local ids is now answered in more than one place, or not at "
        f"all: {users} (indexed lines) from {scan}")


def test_the_scan_notices_a_second_home_when_it_returns():
    # Control for the case above: a decoy where the answer moved twice.
    scan = _map_indexing_functions(
        "def global_to_local_expert_ids(self, ids):\n"
        "    return _expert_map[ids]\n"
        "def other_path(self, ids):\n"
        "    return _expert_map[ids]\n"
    )
    assert scan == {
        "global_to_local_expert_ids": 1,
        "other_path": 1,
    }, f"the scanner answers {scan} on a tree with two homes"
