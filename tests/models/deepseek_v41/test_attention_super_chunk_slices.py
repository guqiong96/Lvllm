# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Super-chunk slicing in the DeepSeek-V4 attention layer.

Two of these loops were live code that could not run: forward() computed the
per-slice metadata list locally and passed only its length down, so the loop
body hit ``own[index]`` as an undefined name, and forward_kv() called a
``super_chunk_slice_count`` helper that does not exist. Both branches only
execute on a super-chunk step (SUB_M > max_num_batched_tokens), which is every
5060 Ti and 3090 super-chunk script, and both sat behind a layer that had to
survive the Engram layers first -- measured 2026-11-11, the fourth failed boot.

No CUDA and no model here: the loop is offset arithmetic over the slice list, so
the fake self only needs the attributes the body reads.
"""

import pytest
import torch
from contextlib import nullcontext

from vllm.models.deepseek_v41 import attention as attn_mod

DeepseekV4Attention = attn_mod.DeepseekV4Attention


class Slice:
    def __init__(self, num_actual_tokens):
        self.num_actual_tokens = num_actual_tokens


class FakeSelf:
    """Only what the two loops read."""

    prefix = "model.layers.3.self_attn"

    def __init__(self, widths):
        self.widths = widths
        self.order = []

    def _forward_single(self, positions, hidden_states, llama_4_scaling=None):
        self.order.append((int(positions.flatten()[0]), hidden_states.shape[0]))
        return hidden_states * 2


def call_super_chunk(widths, monkeypatch):
    eng = FakeSelf(widths)
    own = [Slice(w) for w in widths]
    hidden = torch.arange(sum(widths), dtype=torch.float32).unsqueeze(1)
    positions = torch.arange(sum(widths)).repeat(2, 1)

    entered = []

    class CtxWithSlices:
        attn_metadata = {FakeSelf.prefix: own}

    # The context machinery itself belongs to test_super_chunk_plan.py; here the
    # point is the walk, so record what the loop asks for instead of building a
    # real ForwardContext.
    monkeypatch.setattr(
        attn_mod, "slice_forward_context", lambda ctx, index, prefixes: entered.append(
            (index, tuple(prefixes))
        )
    )
    monkeypatch.setattr(attn_mod, "override_forward_context", lambda _marker: nullcontext())

    out = DeepseekV4Attention._forward_super_chunk(
        eng, CtxWithSlices(), own, positions, hidden, None
    )
    expected = []
    offset = 0
    for width in widths:
        expected.append((offset, width))
        offset += width
    assert eng.order == expected, eng.order
    assert entered == [(i, (FakeSelf.prefix,)) for i in range(len(widths))], entered
    assert torch.equal(out, hidden * 2)
    return out


def test_slices_are_walked_in_order_with_their_own_widths(monkeypatch):
    out = call_super_chunk([1024, 2048], monkeypatch)
    assert out.shape[0] == 3072
    out = call_super_chunk([1, 7, 3], monkeypatch)
    assert out.shape[0] == 11


def test_a_plain_step_is_not_a_super_chunk():
    # Control for the test above: the same helper must report "no slices" for a
    # plain step, otherwise "sliced" would just mean "always sliced" and the
    # ordering assertion above would prove nothing.
    eng = FakeSelf([])
    plain = type("Ctx", (), {"attn_metadata": None})()
    assert DeepseekV4Attention._super_chunk_own(eng, plain) is None
    not_ours = type("Ctx", (), {"attn_metadata": {"other.layer": [Slice(4)]}})()
    assert DeepseekV4Attention._super_chunk_own(eng, not_ours) is None
    sliced = type("Ctx", (), {"attn_metadata": {FakeSelf.prefix: [Slice(4)]}})()
    assert DeepseekV4Attention._super_chunk_own(eng, sliced) is not None


def test_the_swa_metadata_answers_the_walks_width_question():
    # slice_forward_context reads num_actual_tokens on every metadata type;
    # missing it here killed the first prefill with an AttributeError (11-12).
    from vllm.v1.attention.backends.mla.sparse_swa import (
        DeepseekSparseSWAMetadata,
    )

    meta = DeepseekSparseSWAMetadata(
        block_table=torch.zeros(1, dtype=torch.int32),
        slot_mapping=torch.zeros(1, dtype=torch.int64),
        block_size=64,
        num_decode_tokens=3,
        num_prefill_tokens=2048,
    )
    assert meta.num_actual_tokens == 3 + 2048
    only = DeepseekSparseSWAMetadata(
        block_table=torch.zeros(1, dtype=torch.int32),
        slot_mapping=torch.zeros(1, dtype=torch.int64),
        block_size=64,
        num_decode_tokens=0,
        num_prefill_tokens=9,
    )
    assert only.num_actual_tokens == 9
