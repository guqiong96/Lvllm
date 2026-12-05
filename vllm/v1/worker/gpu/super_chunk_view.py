# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Child views of one built attention metadata (super-chunk, one place).

SGLang's super-chunk wrapper builds the batch metadata once and hands every
child a *view* of it; the child never re-runs a builder, so per-slice state
that is computed across the whole batch (compressed-block work lists, visible
block bounds) stays exactly what the full batch computed.

This module is that one place for vLLM: the registry maps a metadata type to a
view function, and `view_metadata` raises for a type nobody registered instead
of quietly rebuilding or passing the parent through.

A view slices the parent's token axis with the child's ``[lo, hi)`` and its
request axis with the child's request rows, trims ``seq_lens`` by the tokens the
child has not reached yet, and recomputes the per-child counters. Fields that
are batch-wide by nature (compression work lists, block sizes, ratios, cache
handles) are shared with the parent.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

__all__ = [
    "has_builder_view",
    "has_view",
    "register_builder_view",
    "slice_request_rows",
    "view_metadata",
]

_VIEWS: dict[str, Any] = {}
# Builder class -> metadata "kind" it produces. Lets the caller decide *before*
# building the parent, so groups without a view never pay for a discarded one.
_BUILDER_KINDS: dict[str, str] = {}


def register_view(metadata_type: type, fn: Any) -> None:
    """Declare how to view one metadata type. Called where the type lives."""
    _VIEWS[metadata_type.__name__] = fn


def has_view(metadata_type: type) -> bool:
    return metadata_type.__name__ in _VIEWS


def register_builder_view(builder_type: type, metadata_type: type) -> None:
    _BUILDER_KINDS[builder_type.__name__] = metadata_type.__name__


def has_builder_view(builder_type: type) -> bool:
    return _BUILDER_KINDS.get(builder_type.__name__) in _VIEWS


def view_metadata(
    metadata: Any,
    lo: int,
    hi: int,
    req_rows: list[int],
    row_prefilling: list[bool] | None = None,
) -> Any:
    """The child view of ``metadata`` covering tokens ``[lo, hi)``.

    ``row_prefilling`` is the batch's own ``is_prefilling`` for the child's
    rows. A row's first chunk has ``seq_len == query_len`` too, so the split
    cannot be inferred from lengths; the caller passes the real flag.
    """
    fn = _VIEWS.get(type(metadata).__name__)
    if fn is None:
        raise NotImplementedError(
            "super-chunk has no child view for metadata type "
            f"{type(metadata).__name__}; register one instead of letting the "
            "builder rebuild per slice"
        )
    return fn(metadata, lo, hi, req_rows, row_prefilling)


def slice_request_rows(
    query_start_loc_cpu: torch.Tensor, lo: int, hi: int
) -> list[int]:
    """Request rows that overlap ``[lo, hi)``.

    The plan cuts on the inner grid as well as on request boundaries, so a row can
    straddle two children; the ``_child_*`` helpers shorten it to its part.
    """
    qsl = query_start_loc_cpu.tolist()
    starts, ends = qsl[:-1], qsl[1:]
    return [r for r in range(len(starts)) if ends[r] > lo and starts[r] < hi]


def _child_seq_lens(
    parent_seq_lens: torch.Tensor,
    query_start_loc_cpu: torch.Tensor,
    lo: int,
    hi: int,
    req_rows: list[int],
) -> torch.Tensor:
    qsl = query_start_loc_cpu.tolist()
    starts, ends = qsl[:-1], qsl[1:]
    values = []
    for r in req_rows:
        consumed = min(hi, ends[r]) - starts[r]
        values.append(int(parent_seq_lens[r]) - ((ends[r] - starts[r]) - consumed))
    return torch.tensor(
        values, dtype=parent_seq_lens.dtype, device=parent_seq_lens.device
    )


def _child_query_start_loc(
    query_start_loc_cpu: torch.Tensor, lo: int, hi: int, req_rows: list[int]
) -> torch.Tensor:
    qsl = query_start_loc_cpu.tolist()
    starts, ends = qsl[:-1], qsl[1:]
    out = [0]
    for r in req_rows:
        out.append(out[-1] + min(hi, ends[r]) - max(lo, starts[r]))
    return torch.tensor(out, dtype=query_start_loc_cpu.dtype)


def _view_qsa_main(meta: Any, lo: int, hi: int, req_rows: list[int],
                  row_prefilling: list[bool] | None) -> Any:
    """Qwen3.8 main QSA metadata: token slot mapping, per-request block table."""
    token_slice = slice(lo, hi)
    return replace(
        meta,
        num_actual_tokens=hi - lo,
        max_query_len=meta.max_query_len,
        block_table=meta.block_table[req_rows],
        slot_mapping=meta.slot_mapping[token_slice],
    )


def _child_work_list(work: torch.Tensor, req_rows: list[int]) -> torch.Tensor:
    """Re-base the request column of the compression work list onto child rows.

    Every other array that pass reads is the child's, and the copy orders the read
    after the batch's fill on the same stream.
    """
    child = work.clone()
    if not req_rows:
        child[:, 0] = -1
        return child
    rows = torch.tensor(req_rows, dtype=work[:, 0].dtype, device=work.device)
    named = work[:, 0] >= 0
    req = work[:, 0].clamp_min(0)
    pos = torch.searchsorted(rows, req).clamp(max=rows.numel() - 1)
    owned = named & (rows[pos] == req)
    child[:, 0] = torch.where(owned, pos, torch.full_like(req, -1))
    return child


def _view_qsa_indexer(meta: Any, lo: int, hi: int, req_rows: list[int],
                     row_prefilling: list[bool] | None) -> Any:
    """Qwen3.8 QSA indexer metadata.

    ``k_work_metadata`` keeps the batch's item list but with its request column
    re-based onto child rows: the list is batch-wide, yet every array the pass
    looks up with that column is the child's.  The visible bound is recomputed from
    each child row's own prefix, so a query cannot see compressed blocks past its
    slice.
    """
    token_slice = slice(lo, hi)
    seq_lens = _child_seq_lens(meta.seq_lens, meta.query_start_loc, lo, hi, req_rows)
    qsl = _child_query_start_loc(meta.query_start_loc, lo, hi, req_rows)
    first_row = req_rows[0]
    token_to_req = meta.token_to_req[token_slice] - first_row
    logical = meta.logical_positions[token_slice]
    rows_for_token = seq_lens.index_select(0, token_to_req.long())
    visible = torch.minimum(logical + 1, rows_for_token) // meta.compress_ratio
    visible = visible.clamp_min_(0).to(meta.visible_blocks.dtype)
    if row_prefilling is None:
        raise ValueError(
            "QSA indexer child view needs the batch's is_prefilling rows"
        )
    prefilling = torch.tensor(row_prefilling, dtype=torch.bool)
    query_lens = qsl[1:] - qsl[:-1]
    num_prefills = int(prefilling.sum().item())
    num_prefill_tokens = int(query_lens[prefilling].sum().item())
    num_decodes = len(req_rows) - num_prefills
    num_decode_tokens = (hi - lo) - num_prefill_tokens
    return replace(
        meta,
        block_table=meta.block_table[req_rows],
        slot_mapping=meta.slot_mapping[token_slice],
        # The metadata kernel reads this one by the child's own token index, so
        # it is a token-axis field like the two above, not a batch-wide one.
        common_slot_mapping=meta.common_slot_mapping[token_slice],
        seq_lens=seq_lens,
        query_start_loc=qsl.to(meta.query_start_loc.device),
        k_work_metadata=_child_work_list(meta.k_work_metadata, req_rows),
        token_to_req=token_to_req,
        logical_positions=logical,
        visible_blocks=visible,
        num_actual_tokens=hi - lo,
        num_decodes=num_decodes,
        num_decode_tokens=num_decode_tokens,
        num_prefills=num_prefills,
        num_prefill_tokens=num_prefill_tokens,
        max_query_len=int(query_lens.max().item()) if len(req_rows) else 0,
        max_seq_len=int(seq_lens.max().item()) if len(req_rows) else 0,
    )


def _register_qsa_views() -> None:
    from vllm.models.qwen4_exp.common.qsa import (
        Qwen4ExpQSAMetadata,
        Qwen4ExpQSAMetadataBuilder,
    )
    from vllm.models.qwen4_exp.common.qsa_indexer import (
        QSAIndexerMetadata,
        QSAIndexerMetadataBuilder,
    )

    register_view(Qwen4ExpQSAMetadata, _view_qsa_main)
    register_view(QSAIndexerMetadata, _view_qsa_indexer)
    register_builder_view(Qwen4ExpQSAMetadataBuilder, Qwen4ExpQSAMetadata)
    register_builder_view(QSAIndexerMetadataBuilder, QSAIndexerMetadata)


_register_qsa_views()
