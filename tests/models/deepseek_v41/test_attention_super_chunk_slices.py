# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Super-chunk slicing in the DeepSeek-V4 attention layer.

Three of these paths were live code that could not run: forward() computed the
per-slice metadata list locally and passed only its length down, so the loop
body hit ``own[index]`` as an undefined name, and forward_kv() called a
``super_chunk_slice_count`` helper that does not exist (measured 2026-11-11, the
fourth failed boot). Detection then still stopped at the Attention name, which
is keyed in the metadata only on kv-source layers, so the first wide step of
DeepSeek-V4.1-Flash / 2x3090 walked nothing and read the slice container as one
metadata (``'SuperChunkChildren' object has no attribute 'slot_mapping'``,
measured 2026-12-10, in ``_fused_qnorm_rope_kv_insert``).

No CUDA and no model here: the loop is offset arithmetic over the slice list, so
the fake self only needs the attributes the body reads.
"""

import torch
from contextlib import nullcontext

from vllm.models.deepseek_v41 import attention as attn_mod

DeepseekV4Attention = attn_mod.DeepseekV4Attention

ATTN = "model.layers.3.self_attn.attn"
SWA = "model.layers.3.self_attn.attn.swa_cache"


class Slice:
    def __init__(self, num_actual_tokens):
        self.num_actual_tokens = num_actual_tokens


class FakeSelf:
    """Only what the two loops read."""

    prefix = ATTN
    _super_chunk_own = DeepseekV4Attention._super_chunk_own
    _super_chunk_grid = DeepseekV4Attention._super_chunk_grid
    swa_cache_layer = type("Cache", (), {"prefix": SWA})()

    def __init__(self, widths):
        self.widths = widths
        self.order = []

    def _forward_single(self, positions, hidden_states, llama_4_scaling=None):
        self.order.append((int(positions.flatten()[0]), hidden_states.shape[0]))
        return hidden_states * 2


def call_super_chunk(widths, monkeypatch, metadata=None):
    eng = FakeSelf(widths)
    own = [Slice(w) for w in widths]
    if metadata is None:
        # The kv-source layout: the Attention name itself owns a cache.
        metadata = {ATTN: own}
    hidden = torch.arange(sum(widths), dtype=torch.float32).unsqueeze(1)
    positions = torch.arange(sum(widths)).repeat(2, 1)

    entered = []

    class CtxWithSlices:
        pass

    ctx = CtxWithSlices()
    ctx.attn_metadata = metadata

    # The context machinery itself belongs to test_super_chunk_plan.py; here
    # the point is the walk, so record what the loop asks for.
    monkeypatch.setattr(
        attn_mod, "slice_forward_context", lambda ctx, index, prefixes: entered.append(
            (index, tuple(prefixes))
        )
    )
    monkeypatch.setattr(
        attn_mod,
        "override_forward_context",
        lambda _marker: nullcontext(),
    )

    out = DeepseekV4Attention._forward_super_chunk(
        eng, ctx, own, positions, hidden, None
    )
    expected = []
    offset = 0
    for width in widths:
        expected.append((offset, width))
        offset += width
    assert eng.order == expected, eng.order
    assert entered == [(i, (ATTN, SWA)) for i in range(len(widths))], entered
    assert torch.equal(out, hidden * 2)
    return out


def test_slices_are_walked_in_order_with_their_own_widths(monkeypatch):
    out = call_super_chunk([1024, 2048], monkeypatch)
    assert out.shape[0] == 3072
    out = call_super_chunk([1, 7, 3], monkeypatch)
    assert out.shape[0] == 11


def test_a_layer_whose_cache_owns_the_grid_walks_it_too(monkeypatch):
    """The engine layout: only the cache module's name is keyed."""
    own = [Slice(5), Slice(3)]
    call_super_chunk([5, 3], monkeypatch, metadata={SWA: own})


def test_a_plain_step_is_not_a_super_chunk():
    # Control: the same helper must report "no slices" for a plain step, or
    # the assertions above would just mean "always sliced".
    eng = FakeSelf([])
    plain = type("Ctx", (), {"attn_metadata": None})()
    assert DeepseekV4Attention._super_chunk_own(eng, plain) is None
    not_ours = type("Ctx", (), {"attn_metadata": {"other.layer": [Slice(4)]}})()
    assert DeepseekV4Attention._super_chunk_own(eng, not_ours) is None
    single = type("Ctx", (), {"attn_metadata": {ATTN: Slice(4), SWA: Slice(4)}})()
    assert DeepseekV4Attention._super_chunk_own(eng, single) is None


def test_either_grid_name_reports_the_step():
    eng = FakeSelf([])
    by_attention = [Slice(4)]
    ctx_a = type("Ctx", (), {"attn_metadata": {ATTN: by_attention}})()
    by_cache = [Slice(4)]
    ctx_c = type("Ctx", (), {"attn_metadata": {SWA: by_cache}})()
    assert DeepseekV4Attention._super_chunk_own(eng, ctx_a) is by_attention
    assert DeepseekV4Attention._super_chunk_own(eng, ctx_c) is by_cache


def test_the_real_slicer_answers_the_cache_owned_grid():
    """Unkeyed names must not stop the slicer: it cuts every same-width entry.

    This is the junction of the fix -- the walk names [attn, swa], the attn
    name owns no metadata on a non-kv-source layer, and the indexer entry is
    on neither list yet has to arrive cut.
    """
    from vllm.forward_context import ForwardContext, slice_forward_context

    def children():
        return [Slice(5), Slice(3)]

    indexer = children()
    other = Slice(8)
    ctx = ForwardContext(
        no_compile_layers={},
        slot_mapping={},
        attn_metadata={SWA: children(), f"{ATTN}.indexer": indexer, "plain.layer": other},
    )
    for index, width in enumerate((5, 3)):
        cut = slice_forward_context(ctx, index, FakeSelf([5, 3])._super_chunk_grid())
        assert cut.attn_metadata[SWA].num_actual_tokens == width
        assert cut.attn_metadata[f"{ATTN}.indexer"] is indexer[index]
        assert cut.attn_metadata["plain.layer"] is other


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
