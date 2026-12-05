# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The super-chunk QSA walk calls the same two things the ordinary path calls.

``_forward_attn_super_chunk`` prepares once on the parent batch and then runs
attention per slice, so it re-implements calls ``_run_qsa`` also makes. Nothing
compares them at runtime, and a service only finds out when a slice raises. So
each call is bound against the live signature of the callee: agreeing by
accident is not possible, and either side drifting fails here."""

import inspect
from types import SimpleNamespace

import pytest
import torch

# qsa.py reaches its own package through model.py; importing it first hits the
# package's own cycle.
from vllm.models.qwen4_exp.nvidia import model  # noqa: F401
from vllm.models.qwen4_exp.nvidia import qsa as qsa_module
from vllm.models.qwen4_exp.nvidia.qsa_indexer import QSAIndexer


class _Indexer:
    """Records how the walk called the indexer and returns a legal selection."""

    def __init__(self, rows: int, block_topk: int) -> None:
        self.block_topk = block_topk
        self.skip_topk = False
        self.raw_key_cache = SimpleNamespace(prefix="indexer.raw")
        self.selected = torch.zeros(rows, block_topk, dtype=torch.int32)
        self.calls: list[tuple[tuple, dict]] = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.selected, (torch.zeros(4, 8), torch.zeros(4, 8))


def _layer(rows: int = 4, block_topk: int = 3):
    layer = qsa_module.Qwen4ExpQSAAttention.__new__(
        qsa_module.Qwen4ExpQSAAttention
    )
    layer.layer_name = "model.layers.0.attn"
    layer.kv_cache = torch.zeros(1)
    layer.index_group = None
    layer.indexer = _Indexer(rows, block_topk)
    layer.topk_indices_buffer = torch.zeros(rows, block_topk, dtype=torch.int32)
    layer.topk_positions_buffer = None
    layer.impl = SimpleNamespace(
        kv_view=lambda resident: resident,
        do_kv_cache_update=lambda *a: None,
    )
    main = SimpleNamespace(slot_mapping=torch.arange(rows, dtype=torch.int64))
    indexer_metadata = SimpleNamespace(
        logical_positions=torch.arange(rows, dtype=torch.int64)
    )
    forward_context = SimpleNamespace(
        attn_metadata={
            layer.layer_name: main,
            layer.indexer.raw_key_cache.prefix: indexer_metadata,
        }
    )
    return layer, forward_context


def test_the_whole_batch_prepare_calls_the_indexer_it_ships(monkeypatch) -> None:
    """One call per forward, on the parent batch, with the callee's own args."""
    layer, ctx = _layer()
    monkeypatch.setattr(
        qsa_module, "get_forward_context", lambda: ctx, raising=False
    )
    projected_qk = torch.zeros(4, 16)
    positions = torch.arange(4)
    query, gate, selection = layer._qsa_prepare(
        projected_qk,
        positions,
        None,
        None,
        None,
        None,
        torch.zeros(4, 32),
        4,
    )
    (args, kwargs), = layer.indexer.calls
    # The control is the bind itself: a parameter renamed or dropped on either
    # side raises here instead of on the first super-chunk step.
    inspect.signature(QSAIndexer.forward).bind(layer, *args, **kwargs)
    assert kwargs["attn"] is layer
    assert selection is layer.indexer.selected, (
        "attention is handed a buffer the indexer never wrote"
    )
    assert selection.shape == (4, layer.indexer.block_topk)
    assert query is not None and gate is not None


def test_the_prepare_records_the_positions_the_selection_was_taken_at(
    monkeypatch,
) -> None:
    """`skip_topk` reuses a selection from an earlier step, so the positions it
    was selected against have to travel in a buffer of their own."""
    layer, ctx = _layer()
    layer.topk_positions_buffer = torch.full((4,), -1, dtype=torch.int64)
    monkeypatch.setattr(
        qsa_module, "get_forward_context", lambda: ctx, raising=False
    )
    layer._qsa_prepare(
        torch.zeros(4, 16), torch.arange(4), None, None, None, None,
        torch.zeros(4, 32), 4,
    )
    assert layer.topk_positions_buffer.tolist() == [0, 1, 2, 3]
    layer.indexer.skip_topk = True
    layer.topk_positions_buffer.fill_(-1)
    layer._qsa_prepare(
        torch.zeros(4, 16), torch.arange(4), None, None, None, None,
        torch.zeros(4, 32), 4,
    )
    assert layer.topk_positions_buffer.tolist() == [-1, -1, -1, -1], (
        "a reused selection's positions were overwritten by a step that made "
        "no selection"
    )


@pytest.mark.parametrize("offset,rows", [(0, 2), (2, 2)])
def test_a_slice_reads_its_own_rows_of_the_reused_positions(
    monkeypatch, offset: int, rows: int
) -> None:
    """Attention gets the slice's rows of that buffer, never the whole step's."""
    layer, ctx = _layer()
    layer.topk_positions_buffer = torch.arange(4) * 10
    layer._max_decode_query_len = 1
    seen: dict = {}
    layer.impl = SimpleNamespace(
        kv_view=lambda resident: resident,
        forward=lambda *a, **kwargs: seen.update(kwargs),
    )
    monkeypatch.setattr(
        qsa_module, "get_forward_context", lambda: ctx, raising=False
    )
    main = SimpleNamespace(
        num_actual_tokens=rows,
        max_query_len=rows,
        slot_mapping=torch.arange(rows, dtype=torch.int64),
    )
    layer._qsa_attn(
        torch.zeros(rows, 8),
        torch.zeros(rows, 8),
        torch.zeros(rows, 8),
        main,
        SimpleNamespace(
            token_to_req=torch.zeros(rows, dtype=torch.int32),
            logical_positions=torch.arange(rows) + offset,
        ),
        torch.zeros(rows, 3, dtype=torch.int32),
        torch.zeros(rows, 3, dtype=torch.int32),
        token_offset=offset,
    )
    assert seen["positions"].tolist() == [
        (offset + i) * 10 for i in range(rows)
    ]
