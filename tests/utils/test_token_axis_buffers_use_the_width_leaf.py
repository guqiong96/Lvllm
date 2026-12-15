# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Token-axis buffers are sized by the width a step reaches, not the raw knob.

One leaf says how wide a forward can be (``get_forward_token_width`` /
``super_chunk_buffer_rows``). A buffer whose rows are one token per row that is
sized by ``scheduler_config.max_num_batched_tokens`` instead is undersized as
soon as super-chunk admits more rows, and the first wide step writes past it
with no error until the allocator or a neighbour pays. The rule is a ratchet
over the whole package: upstream merges add such a line by adding upstream code.

``RAW_BUDGET_DEBT`` is that ratchet's baseline: 50 sites in 41 files,
each one a token-axis buffer still sized by the raw knob. It is the debt, not a
blessing -- a new site fails, and a site that was fixed must be deleted here.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

VLLM_PKG = Path(__file__).resolve().parents[2] / "vllm"

WIDTH_LEAFS = ("get_forward_token_width", "super_chunk_buffer_rows")
ALLOCANTS = ("empty", "zeros", "ones", "full", "new_empty", "new_zeros")
RAW_BUDGET = "max_num_batched_tokens"

RAW_BUDGET_DEBT = {
    'vllm/model_executor/models/cohere_compass.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/model_executor/models/deepseek_mtp.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/model_executor/models/deepseek_v2.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/model_executor/models/gemma3n_mm.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/model_executor/models/gemma4_mm.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/model_executor/models/gemma4_unified.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/model_executor/models/glm4_moe_lite.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/model_executor/models/glm4_moe_lite_mtp.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/model_executor/models/kanana_v_decide.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/model_executor/models/qwen3_omni_moe_thinker.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/model_executor/models/qwen3_vl.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/model_executor/models/qwen3_vl_moe.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/model_executor/models/transformers/causal.py': [
        'self.vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/model_executor/models/whisper_causal.py': [
        'sched.max_num_batched_tokens * block_pool_size',
    ],
    'vllm/models/deepseek_v32/amd/model.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/deepseek_v32/amd/mtp.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/deepseek_v32/nvidia/model.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/deepseek_v32/nvidia/mtp.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/deepseek_v4/amd/model.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/deepseek_v4/amd/mtp.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/deepseek_v4/cpu/model.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/deepseek_v4/xpu/model.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/deepseek_v4/xpu/mtp.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/deepseek_v41/amd/dspark.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/deepseek_v41/amd/model.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
        'vllm_config.scheduler_config.max_num_batched_tokens',
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/dots3_note/nvidia/model.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/glm5next/common/model.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/glm5next/common/mtp.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/hy_v4/amd/model.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/hy_v4/nvidia/model.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/hy_v4/nvidia/mtp.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/kimi_k3/amd/linear.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/kimi_k3/nvidia/dsa.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens + dcp_kg_slack',
    ],
    'vllm/models/kimi_k3/nvidia/model.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens + dcp_kg_slack',
    ],
    'vllm/models/kimi_k3/xpu/linear.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/minimax_m3/common/indexer.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/minimax_m3/nvidia/indexer_msa.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/qwen4_exp/amd/model.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/models/qwen4_exp/xpu/model.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
        'vllm_config.scheduler_config.max_num_batched_tokens',
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
    'vllm/v1/attention/backends/flashinfer.py': [
        'self.max_num_batched_tokens',
    ],
    'vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py': [
        'vllm_config.scheduler_config.max_num_batched_tokens',
    ],
}


def _rows_argument_expressions(call: ast.Call) -> list[ast.expr]:
    """The arguments that can set the row count of an allocation."""
    rows: list[ast.expr] = []
    if call.args:
        first = call.args[0]
        if isinstance(first, (ast.Tuple, ast.List)):
            if first.elts:
                rows.append(first.elts[0])
        elif not isinstance(first, ast.Constant):
            rows.append(first)
    for kw in call.keywords:
        if kw.arg in ("size", "shape"):
            value = kw.value
            if isinstance(value, (ast.Tuple, ast.List)):
                if value.elts:
                    rows.append(value.elts[0])
            else:
                rows.append(value)
    return rows


def _dotted(node: ast.Attribute) -> str | None:
    parts: list[str] = []
    current: ast.expr = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    return ".".join(reversed(parts))


def _leaf_assigned_attrs(tree: ast.AST) -> set[str]:
    """Attribute paths a width leaf assigned, e.g. the common
    ``self.max_num_batched_tokens = get_forward_token_width(...)``. Reading one
    in a rows position is the leaf, not the knob, even though it shares the
    knob's name."""
    safe: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        reaches_leaf = any(
            isinstance(v, ast.Call)
            and isinstance(v.func, ast.Name)
            and v.func.id in WIDTH_LEAFS
            for v in ast.walk(node.value)
        )
        if not reaches_leaf:
            continue
        for target in node.targets:
            if isinstance(target, ast.Attribute):
                path = _dotted(target)
                if path:
                    safe.add(path)
    return safe


def _raw_sites_in(src: str) -> list[str]:
    """Row counts naming the raw budget, ignoring any reached through a leaf.

    Only a budget named in the rows position counts: an alias-mediated use is a
    data-flow question, and a gate that guesses reads as noise and gets ignored.
    """
    found: list[str] = []
    tree = ast.parse(src)
    safe_attrs = _leaf_assigned_attrs(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.attr if isinstance(node.func, ast.Attribute) else None
        if name not in ALLOCANTS:
            continue
        for rows in _rows_argument_expressions(node):
            named = any(
                isinstance(sub, ast.Attribute)
                and sub.attr.endswith(RAW_BUDGET)
                and _dotted(sub) not in safe_attrs
                for sub in ast.walk(rows)
            )
            reached_leaf = any(
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id in WIDTH_LEAFS
                for sub in ast.walk(rows)
            )
            if named and not reached_leaf:
                found.append(ast.unparse(rows))
    return found


def _package_sites() -> dict[str, list[str]]:
    sites: dict[str, list[str]] = {}
    for py in sorted(VLLM_PKG.rglob("*.py")):
        if "__pycache__" in py.parts:
            continue
        found = _raw_sites_in(py.read_text(encoding="utf-8"))
        if found:
            sites[str(py.relative_to(VLLM_PKG.parent))] = sorted(found)
    return sites


def test_no_raw_budget_site_outside_the_debt_list():
    extra = {
        path: sorted(set(exprs) - set(RAW_BUDGET_DEBT.get(path, [])))
        for path, exprs in _package_sites().items()
    }
    extra = {p: e for p, e in extra.items() if e}
    assert not extra, "token-axis buffers newly sized by the raw budget:\n" + "\n".join(
        f"  {p}: {', '.join(e)}" for p, e in sorted(extra.items())
    )


def test_the_debt_list_is_not_a_ratchet_that_rots():
    """A fixed site must be deleted from the baseline, or the list lies."""
    present = _package_sites()
    stale = {
        path: sorted(set(exprs) - set(present.get(path, [])))
        for path, exprs in RAW_BUDGET_DEBT.items()
    }
    stale = {p: e for p, e in stale.items() if e}
    assert not stale, "debt entries that no longer exist, delete them:\n" + "\n".join(
        f"  {p}: {', '.join(e)}" for p, e in sorted(stale.items())
    )


def test_the_scanner_reports_the_shape_it_claims_to_find(tmp_path):
    """A scanner blind to the bad shape would certify every budget."""
    bad = tmp_path / "bad.py"
    bad.write_text(
        "import torch\n"
        "def f(cfg):\n"
        f"    return torch.empty(cfg.scheduler_config.{RAW_BUDGET}, 64)\n",
        encoding="utf-8",
    )
    assert _raw_sites_in(bad.read_text(encoding="utf-8")), "raw-budget site missed"
    twice = _raw_sites_in(
        "import torch\n"
        "def f(cfg):\n"
        f"    a = torch.empty(cfg.scheduler_config.{RAW_BUDGET}, 8)\n"
        f"    b = torch.empty(cfg.scheduler_config.{RAW_BUDGET}, 16)\n"
        "    return a, b\n"
    )
    assert len(twice) == 2, f"a repeat of the same shape must count twice: {twice}"
    good = tmp_path / "good.py"
    good.write_text(
        "import torch\n"
        "def f(cfg):\n"
        f"    return torch.empty(get_forward_token_width("
        f"cfg.scheduler_config.{RAW_BUDGET}), 64)\n",
        encoding="utf-8",
    )
    assert _raw_sites_in(good.read_text(encoding="utf-8")) == [], (
        "a buffer sized by the width leaf must not be reported"
    )
