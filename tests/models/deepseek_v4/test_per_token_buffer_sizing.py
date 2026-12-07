# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""No per-token buffer may be sized by the scheduler's inner width.

A super-chunk forward carries max(inner, SUB_M) rows, so a buffer indexed by a
step row and sized by scheduler_config.max_num_batched_tokens is written past
its end by the band that starts beyond it. That surfaces as a later layer's
non-finite output, or as an illegal access in whichever neighbouring allocation
took the overflow -- never as an out-of-bounds error.
"""

import ast
from pathlib import Path

from vllm.utils.lk_moe_env import get_forward_token_width

INNER = 1024
SUB_M = 16384

# The dsv4 attention path a super-chunk step runs through.
FILES = (
    "models/deepseek_v4/attention.py",
    "models/deepseek_v4/compressor.py",
    "models/deepseek_v4/sparse_mla.py",
    "models/deepseek_v4/nvidia/model.py",
    "models/deepseek_v4/nvidia/dspark.py",
    "models/deepseek_v4/nvidia/mtp.py",
    "models/deepseek_v4/nvidia/flashmla.py",
    "models/deepseek_v4/nvidia/flashinfer_sparse.py",
    "v1/attention/backends/mla/sparse_swa.py",
    "model_executor/layers/sparse_attn_indexer.py",
)

ROOT = Path(__file__).resolve().parents[3] / "vllm"

_ALLOCATORS = ("torch.empty", "torch.zeros", "torch.full")


def _parents(tree):
    out = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            out[child] = node
    return out


def _row_sized_uses(path: Path):
    """Lines where the inner width becomes a buffer's row count.

    Only the syntax tree decides: a nearby import of the home proves nothing, so
    the value has to sit inside a get_forward_token_width() call to count as
    sized by the width one forward carries.
    """
    tree = ast.parse(path.read_text())
    parent = _parents(tree)

    def in_home(node):
        while node in parent:
            node = parent[node]
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", getattr(node.func, "attr", ""))
                == "get_forward_token_width"
            ):
                return True
        return False

    def is_row_count(node):
        """A buffer dimension or the row-width variable, not a step cap."""
        while node in parent:
            upper = parent[node]
            if isinstance(upper, ast.Call):
                if ast.unparse(upper.func) in _ALLOCATORS:
                    return True
                return False
            if isinstance(upper, ast.Assign) and any(
                isinstance(target, (ast.Name, ast.Attribute))
                and str(getattr(target, "id", getattr(target, "attr", ""))).endswith(
                    "max_num_batched_tokens"
                )
                for target in upper.targets
            ):
                return True
            if isinstance(upper, ast.keyword):
                node = upper
                continue
            return False
        return False

    bad = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute) or node.attr != "max_num_batched_tokens":
            continue
        if not isinstance(node.value, ast.Attribute) or node.value.attr != "scheduler_config":
            continue
        if not is_row_count(node) or in_home(node):
            continue
        bad.append(node.lineno)
    return bad


def test_no_dsv4_buffer_sizes_rows_by_the_inner_width():
    offenders = {
        f: lines
        for f in FILES
        for lines in [_row_sized_uses(ROOT / f)]
        if lines
    }
    assert not offenders, (
        "sized by the inner width, so a super-chunk band writes past the end "
        f"(use get_forward_token_width): {offenders}"
    )


def test_the_home_is_wider_than_the_inner_width(monkeypatch):
    monkeypatch.setenv("LK_MOE_HYBRID_ENABLED", "1")
    monkeypatch.setenv("LK_GPU_PREFILL_MIN_TOKENS", "1024")
    monkeypatch.setenv("LK_GPU_PREFILL_SUB_M", str(SUB_M))
    assert get_forward_token_width(INNER) == SUB_M
