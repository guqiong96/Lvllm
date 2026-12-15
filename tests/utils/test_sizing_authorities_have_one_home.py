# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The width and split authorities have exactly one definition each.

How wide a step can be, and where a step is cut, are addressed by one pair of
leaves; every per-step buffer and every scan bound reads them. A merge that
leaves a second definition behind -- a conflict resolved by keeping both sides,
or upstream growing its own helper next to ours -- gives two answers to the same
question, and the one that is wrong shows up only as a corrupted step.
"""

from __future__ import annotations

import ast
from pathlib import Path

VLLM_PKG = Path(__file__).resolve().parents[2] / "vllm"

# name -> the one file allowed to define it
AUTHORITIES = {
    "get_forward_token_width": "vllm/utils/lk_moe_env.py",
    "super_chunk_buffer_rows": "vllm/v1/attention/backend.py",
    "super_chunk_region_stride_rows": "vllm/v1/attention/backend.py",
    "super_chunk_slice_width": "vllm/forward_context.py",
    "super_chunk_slice_count": "vllm/forward_context.py",
    "compute_token_bounds": "vllm/v1/worker/gpu/super_chunk_plan.py",
    "declare_step_streams": "vllm/v1/worker/gpu/super_chunk_plan.py",
    "declare_step_stream_bytes": "vllm/v1/worker/gpu/super_chunk_plan.py",
    "step_stream_terms": "vllm/v1/worker/gpu/super_chunk_plan.py",
    "_super_chunk_token_bounds": "vllm/model_executor/layers/attention/attention.py",
    "declared_terms": "vllm/utils/vram_contract.py",
    "indexer_logits_bytes": "vllm/utils/vram_contract.py",
}


def _definitions(root: Path) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {name: [] for name in AUTHORITIES}
    for py in sorted(root.rglob("*.py")):
        if "__pycache__" in py.parts:
            continue
        rel = str(py.relative_to(root.parent)) if root in py.parents else py.name
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in found:
                    found[node.name].append(f"{rel}:{node.lineno}")
            elif isinstance(node, ast.Assign):
                # A rebind (alias, or a wrapper installed at import time) also
                # gives the name a second home.
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in found:
                        found[target.id].append(f"{rel}:{node.lineno} (bind)")
    return found


def test_each_authority_is_defined_once_in_its_own_file():
    bad = {}
    for name, sites in _definitions(VLLM_PKG).items():
        expected = AUTHORITIES[name]
        if len(sites) != 1 or not sites[0].startswith(expected + ":"):
            bad[name] = {"expected": expected, "found": sites}
    assert not bad, "authorities without exactly one home:\n" + "\n".join(
        f"  {n}: want {v['expected']}, found {v['found']}" for n, v in sorted(bad.items())
    )


def test_the_scanner_reports_a_second_home(tmp_path):
    """A gate that cannot see a duplicate is not checking for duplicates."""
    first = tmp_path / "vllm" / "a.py"
    first.parent.mkdir(parents=True)
    first.write_text("def get_forward_token_width(n):\n    return n\n", encoding="utf-8")
    assert _definitions(tmp_path / "vllm")["get_forward_token_width"] == ["vllm/a.py:1"]
    twin = tmp_path / "vllm" / "b.py"
    twin.write_text("get_forward_token_width = lambda n: n\n", encoding="utf-8")
    assert len(_definitions(tmp_path / "vllm")["get_forward_token_width"]) == 2, (
        "a copy in another file, or a rebind, must be reported"
    )
