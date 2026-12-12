# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The streams a QSA step holds at full width are charged, not assumed absent.

`qsa_prepare` runs once per forward -- re-entering it per slice would redo
per-forward compression state on a partial batch -- so its two output buffers
carry the whole step's rows.  A step that skips attention never allocates them,
which is exactly the step the KV cache is sized from, and the shortfall surfaced
as ``Tried to allocate 188.00 MiB`` inside `qsa_prepare` on the first wide
prefill.  The allocation and the charge must be one expression, so the tests
below check the number against buffers built the way the allocation builds them
and check that neither side grew its own arithmetic.
"""

import ast
from pathlib import Path

import pytest
import torch
from vllm import envs

from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import (
    main_preprocess_bytes,
    main_preprocess_q_heads,
)

# What the arm that OOMed had: 24 Q heads and 2 KV heads over TP=2, head_dim 256.
Q_HEADS, KV_HEADS, HEAD_DIM, TP = 24, 2, 256, 2
ROWS = 32_000


def _packed_qkv_width(q_heads: int, kv_heads: int, head_dim: int) -> int:
    """Q and gate packed beside K and V, which is what QKVParallelLinear builds
    for a gated model: two copies of each head set."""
    return 2 * (q_heads + kv_heads) * head_dim


def _charge(rows: int, q_dtype: torch.dtype, gate_dtype: torch.dtype = torch.bfloat16):
    return main_preprocess_bytes(
        rows,
        _packed_qkv_width(Q_HEADS // TP, KV_HEADS // TP, HEAD_DIM),
        KV_HEADS // TP,
        HEAD_DIM,
        q_dtype,
        False,
        gate_dtype,
    )


def test_the_charge_equals_the_two_buffers_the_prepare_allocates():
    q_heads = main_preprocess_q_heads(
        _packed_qkv_width(Q_HEADS // TP, KV_HEADS // TP, HEAD_DIM),
        KV_HEADS // TP,
        HEAD_DIM,
    )
    gate = torch.empty(ROWS, q_heads, HEAD_DIM, dtype=torch.bfloat16)
    q = torch.empty(ROWS, q_heads, HEAD_DIM, dtype=torch.float8_e4m3fn)
    assert _charge(ROWS, torch.float8_e4m3fn) == (
        gate.numel() * gate.element_size() + q.numel() * q.element_size()
    )
    # The control: the failing allocation alone was one of these two buffers.
    one = gate.numel() * gate.element_size()
    assert one == pytest.approx(187.5 * 2**20, rel=1e-3), one
    assert _charge(ROWS, torch.float8_e4m3fn) > one


def test_the_head_count_and_the_layer_geometry_agree_under_tp():
    """The division must say the layer's own head count, not a near miss."""
    q_heads = main_preprocess_q_heads(
        _packed_qkv_width(Q_HEADS // TP, KV_HEADS // TP, HEAD_DIM),
        KV_HEADS // TP,
        HEAD_DIM,
    )
    assert q_heads == Q_HEADS // TP == 12
    # Without the packed gate the same division would claim a different count.
    assert main_preprocess_q_heads(
        _packed_qkv_width(Q_HEADS // TP, KV_HEADS // TP, HEAD_DIM) // 2,
        KV_HEADS // TP,
        HEAD_DIM,
    ) != Q_HEADS // TP


def test_an_unpackable_projection_is_an_error_not_a_negative_head_count():
    with pytest.raises(ValueError, match="holds no Q heads"):
        main_preprocess_q_heads(2 * 2 * HEAD_DIM, 2, HEAD_DIM)


def test_the_charge_scales_with_rows_and_with_the_cache_dtype():
    narrow = _charge(1024, torch.float8_e4m3fn)
    wide = _charge(ROWS, torch.float8_e4m3fn)
    assert wide == narrow * (ROWS / 1024)
    bf16_cache = _charge(ROWS, torch.bfloat16)
    assert bf16_cache > wide, "an BF16 cache doubles the Q stream against FP8"


def _source(path: str) -> str:
    return (Path(__file__).resolve().parents[3] / path).read_text(encoding="utf-8")


def test_only_one_place_divides_the_packed_projection_for_q_heads():
    """The allocation and the charge may not hold two versions of one geometry."""
    tree = ast.parse(
        _source("vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py")
    )
    divides = [
        ast.unparse(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.FloorDiv)
        and "main_qkv" in ast.unparse(node)
    ]
    assert not divides, f"the division left the shared helper: {divides}"
    allocate = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "qsa_prepare"
    )
    assert any(
        ast.unparse(c).startswith("main_preprocess_q_heads(")
        for c in ast.walk(allocate)
        if isinstance(c, ast.Call)
    ), "the allocation stopped using the shared expression"


class _Layer:
    """The attributes the profiling charge reads, and nothing else."""

    def __init__(self, q_heads: int, kv_heads: int, head_dim: int, cache_dtype):
        self.num_kv_heads = kv_heads
        self.head_dim = head_dim
        self.kv_cache_torch_dtype = cache_dtype
        self.kv_cache_dtype = "auto"
        self.flashinfer_qsa_supported = False


def test_the_charge_the_profiler_is_handed_includes_the_streams():
    """Runs the charge: a total that dropped the streams must fail this."""
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpQSAAttention

    rows = 4096
    q_heads, kv_heads, head_dim = Q_HEADS // TP, KV_HEADS // TP, HEAD_DIM
    qkv = torch.empty(rows, _packed_qkv_width(q_heads, kv_heads, head_dim)).to(
        torch.bfloat16
    )
    output = torch.empty(rows, q_heads, head_dim).to(torch.bfloat16)
    layer = _Layer(q_heads, kv_heads, head_dim, torch.float8_e4m3fn)
    charged = Qwen4ExpQSAAttention._profiling_step_bytes(layer, output, qkv)
    streams = main_preprocess_bytes(
        rows,
        qkv.shape[1],
        kv_heads,
        head_dim,
        torch.float8_e4m3fn,
        False,
        qkv.dtype,
    )
    assert charged > streams, "the charge stopped including the indexer budgets"
    assert charged - streams == envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 2**20, (
        "the charge is no longer the indexer budget plus the prepare streams"
    )


def test_the_same_charge_is_a_declaration_the_promise_reads():
    """A touch teaches the profiler one step; the promise must last past it."""
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpQSAAttention
    from vllm.v1.worker.gpu import super_chunk_plan

    rows = 4096
    q_heads, kv_heads, head_dim = Q_HEADS // TP, KV_HEADS // TP, HEAD_DIM
    qkv = torch.empty(rows, _packed_qkv_width(q_heads, kv_heads, head_dim)).to(
        torch.bfloat16
    )
    output = torch.empty(rows, q_heads, head_dim).to(torch.bfloat16)
    layer = _Layer(q_heads, kv_heads, head_dim, torch.float8_e4m3fn)
    super_chunk_plan._STEP_STREAM_COSTS.clear()
    charged = Qwen4ExpQSAAttention._profiling_step_bytes(layer, output, qkv)
    costs = super_chunk_plan._STEP_STREAM_COSTS
    assert list(costs) == ["qwen4_exp.qsa_prepare"], "the charge never declared itself"
    assert costs["qwen4_exp.qsa_prepare"](rows) == charged - (
        envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 2**20
    ), "the declared cost and the charged one are two expressions now"
    super_chunk_plan._STEP_STREAM_COSTS.clear()


def test_the_profiling_touch_adds_the_streams_to_the_touched_total():
    """Otherwise the buffer that OOMed a served step is invisible again."""
    tree = ast.parse(_source("vllm/models/qwen4_exp/nvidia/qsa.py"))
    charge = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_profiling_step_bytes"
    )
    assert any(
        ast.unparse(c).startswith("main_preprocess_bytes(")
        for c in ast.walk(charge)
        if isinstance(c, ast.Call)
    ), "the charge dropped the prepare streams"
    run_qsa = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_run_qsa"
    )
    touched = [
        ast.unparse(c)
        for c in ast.walk(run_qsa)
        if isinstance(c, ast.Call)
        and ast.unparse(c).startswith("torch.empty(")
        and "_profiling_step_bytes" in ast.unparse(c)
    ]
    assert touched, "the profiling no-op no longer touches the charged total"
