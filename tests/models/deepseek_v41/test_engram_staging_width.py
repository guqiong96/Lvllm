# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram staging width has to follow the forward width, not the inner chunk.

With the super-chunk on (LK_GPU_PREFILL_SUB_M > --max-num-batched-tokens) the
scheduler admits SUB_M tokens per step and every token-axis buffer is sized at
the width of one forward. The Engram staging rows are such a buffer, and sizing
them at the scheduler's max_num_batched_tokens alone made the first prefill
wider than the inner chunk abort on the lookup's "engram staging buffer too
small" assert.

It used to derive that width itself. These cases now drive the one function the
whole engine asks, through the environment, so a second derivation of the width
cannot pass them.
"""

import ast
import inspect
from pathlib import Path

import pytest
import torch

from vllm.models.deepseek_v41.common import engram as common
from vllm.utils import lk_moe_env

INNER = 1024


@pytest.fixture(autouse=True)
def _tier_on(monkeypatch):
    """The GPU-prefill tier, armed the way a recipe arms it."""
    monkeypatch.setenv("LK_MOE_HYBRID_ENABLED", "1")
    monkeypatch.setenv("LK_GPU_PREFILL_MIN_TOKENS", "1024")


def test_super_chunk_widens_the_staging(monkeypatch):
    monkeypatch.setenv("LK_GPU_PREFILL_SUB_M", "8192")
    assert common._staging_capacity(INNER) == 8192


def test_inner_chunk_is_the_width_without_the_super_chunk(monkeypatch):
    # Controls: the capacity must track the wider of the two, never the smaller.
    monkeypatch.delenv("LK_GPU_PREFILL_SUB_M", raising=False)
    assert common._staging_capacity(INNER) == INNER
    monkeypatch.setenv("LK_GPU_PREFILL_SUB_M", "512")
    assert common._staging_capacity(INNER) == INNER
    monkeypatch.setenv("LK_GPU_PREFILL_SUB_M", "512")
    assert common._staging_capacity(4096) == 4096


@pytest.mark.parametrize("sub_m", ["0", "512", "8192", "32768"])
@pytest.mark.parametrize("inner", [1024, 4096])
def test_the_staging_and_the_forward_agree_on_one_width(
    monkeypatch, sub_m: str, inner: int
):
    monkeypatch.setenv("LK_GPU_PREFILL_SUB_M", sub_m)
    assert common._staging_capacity(inner) == lk_moe_env.get_forward_token_width(
        inner), "the staging derives its width somewhere else than the engine"


def test_the_batched_staging_refuses_a_step_wider_than_its_rows():
    """The batched arms size their rows by the scheduler's inner chunk, so on a
    super-chunk step a slice of them comes up short and the lookup writes rows it
    was never given. Say so instead: measured 2026-12-10, over the wide-step sweep
    that found the Engram layer running unbanded."""
    batch = object.__new__(common.EngramBatch)
    batch.packed_rows = torch.empty(1024, 2, 4, 256, dtype=torch.uint8)
    batch._fits(1024)
    with pytest.raises(ValueError, match="inner chunk"):
        batch._fits(1025)


def test_the_pool_staging_refuses_a_step_wider_than_its_rows():
    pool = pytest.importorskip("vllm.models.deepseek_v41.nvidia.ops.engram_pool")
    batch = object.__new__(pool.PoolEngramBatch)
    batch.fp8_values = torch.empty(2, 1024, 512, dtype=torch.uint8)
    batch._fits(1024)
    with pytest.raises(ValueError, match="inner chunk"):
        batch._fits(2048)


def test_no_token_axis_buffer_in_the_model_is_sized_by_the_inner_chunk_alone():
    """Every buffer indexed by step row asks the one accessor for its width.

    `candidate_block_buffer` is the one exception, and it is here rather than
    silently allowed because its writer -- `CandidateIndexer` -- only exists on
    SM90 (attention.py picks it under capability family 90) and it cuts the buffer
    by the rows it is handed. Fix that arm's width and this test asks for the
    exception to be dropped.
    """
    from vllm.models.deepseek_v41.nvidia import model as nvidia_model

    known = {"candidate_block_buffer"}
    source = Path(inspect.getfile(nvidia_model)).read_text()
    bare = set()
    for node in ast.walk(ast.parse(source)):
        if not (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and node.value.args
            and (
                getattr(node.value.func, "attr", None)
                or getattr(node.value.func, "id", None)
            )
            in ("empty", "empty_like")
        ):
            continue
        first = node.value.args[0]
        names = {
            getattr(sub.func, "id", None) or getattr(sub.func, "attr", None)
            for sub in ast.walk(first)
            if isinstance(sub, ast.Call)
        }
        if any(
            isinstance(sub, ast.Attribute) and sub.attr == "max_num_batched_tokens"
            for sub in ast.walk(first)
        ) and "get_forward_token_width" not in names:
            bare.update(
                getattr(t, "attr", None) or getattr(t, "id", "") for t in node.targets
            )
    assert bare <= known, f"buffers sized by the inner chunk alone: {sorted(bare)}"
    assert bare == known, f"{sorted(known - bare)} follow the rule now: drop the exception"

