# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A super-chunk child is the parent restricted to the child's rows.

The point of a child *view* is that nothing is recomputed for it: whatever the
full batch worked out -- the compression work list, the block tables -- the
child shares. That is also its failure mode: sharing is right for a batch-wide
field and wrong for one that carries a row per token, because a child indexes
the latter from its own first row. A field that kept the parent's length was an
error nowhere in the code -- the child just read rows of the slice before it and
returned a plausible number.

So the checks here are about length and provenance rather than values:

* every field that spans the batch's tokens spans the child's tokens, and is the
  parent's rows of it unless the view recomputes it;
* everything batch-wide is the parent's own object, and no token-axis field is;
* the children tile the step's rows, and each row's own prefix stops at the
  token the child stops at;
* a metadata type or a builder with no registered view says so before the build.
"""

from __future__ import annotations

import dataclasses
import inspect
import re
from unittest.mock import patch

import pytest
import torch

from vllm.models.qwen4_exp.common.qsa import (
    Qwen4ExpQSAMetadata,
    Qwen4ExpQSAMetadataBuilder,
)
from vllm.models.qwen4_exp.common.qsa_indexer import (
    QSAIndexerMetadata,
    QSAIndexerMetadataBuilder,
)
from vllm.v1.worker.gpu import super_chunk_view
from vllm.v1.worker.gpu.super_chunk_view import (
    has_builder_view,
    has_view,
    register_builder_view,
    register_view,
    slice_request_rows,
    view_metadata,
)

COMPRESS_RATIO = 4
BLOCK_COLUMNS = 8

# What a view works out for the child instead of cutting out of the parent: the
# row index is local, and the visible bound follows the child's own prefix.
RECOMPUTED = ("token_to_req", "visible_blocks")


def _indexer_batch(
    query_lens: list[int],
    contexts: list[int] | None = None,
    prefilling: list[bool] | None = None,
    ratio: int = COMPRESS_RATIO,
    pad_tail: int = 0,
) -> tuple[QSAIndexerMetadata, list[bool]]:
    """One step's indexer metadata: a row per request, tokens concatenated.

    ``contexts`` are the tokens a request already owns, so its sequence length is
    ``context + query_len``; ``pad_tail`` leaves that many of the last rows'
    logical positions unassigned, the way the builder pads a batch.
    """
    contexts = contexts or [0] * len(query_lens)
    prefilling = [q > 1 for q in query_lens] if prefilling is None else prefilling
    total = sum(query_lens)
    logical = torch.cat(
        [torch.arange(c, c + q, dtype=torch.int64)
         for c, q in zip(contexts, query_lens)]
    )
    if pad_tail:
        logical[-pad_tail:] = -1
    meta = QSAIndexerMetadata(
        block_table=torch.arange(
            len(query_lens) * BLOCK_COLUMNS, dtype=torch.int32
        ).reshape(len(query_lens), BLOCK_COLUMNS),
        slot_mapping=torch.arange(total, dtype=torch.int64),
        seq_lens=torch.tensor([c + q for c, q in zip(contexts, query_lens)],
                              dtype=torch.int32),
        query_start_loc=torch.tensor([0, *torch.tensor(query_lens).cumsum(0)],
                                     dtype=torch.int32),
        token_to_req=torch.repeat_interleave(
            torch.arange(len(query_lens), dtype=torch.int32),
            torch.tensor(query_lens),
        ),
        logical_positions=logical,
        visible_blocks=torch.zeros(total, dtype=torch.int32),
        k_work_metadata=torch.arange(
            2 * len(query_lens), dtype=torch.int32
        ).reshape(len(query_lens), 2),
        common_slot_mapping=torch.arange(total, dtype=torch.int64),
        num_actual_tokens=total,
        num_decodes=sum(not p for p in prefilling),
        num_decode_tokens=sum(q for q, p in zip(query_lens, prefilling) if not p),
        num_prefills=sum(prefilling),
        num_prefill_tokens=sum(q for q, p in zip(query_lens, prefilling) if p),
        max_query_len=max(query_lens),
        decode_query_len=1,
        max_seq_len=max(c + q for c, q in zip(contexts, query_lens)),
        storage_block_size=64,
        compress_ratio=ratio,
    )
    return meta, prefilling


def _main_batch(query_lens: list[int]) -> Qwen4ExpQSAMetadata:
    total = sum(query_lens)
    return Qwen4ExpQSAMetadata(
        num_actual_tokens=total,
        max_query_len=max(query_lens),
        block_table=torch.arange(
            len(query_lens) * BLOCK_COLUMNS, dtype=torch.int32
        ).reshape(len(query_lens), BLOCK_COLUMNS),
        slot_mapping=torch.arange(total, dtype=torch.int64),
    )


def _cuts(total: int, inner: int) -> list[tuple[int, int]]:
    return [(lo, min(lo + inner, total)) for lo in range(0, total, inner)]


def _children(meta, bounds, prefilling, qsl=None):
    # The caller of a view asks for rows with the step's own query_start_loc, not
    # with one derived from the metadata it is about to cut.
    qsl = meta.query_start_loc if qsl is None else qsl
    out = []
    for lo, hi in bounds:
        rows = slice_request_rows(qsl, lo, hi)
        child = view_metadata(meta, lo, hi, rows, [bool(prefilling[r]) for r in rows])
        out.append((lo, hi, rows, child))
    return out


def _starts(query_lens: list[int]) -> list[int]:
    return [0, *torch.tensor(query_lens).cumsum(0)[:-1]]


def _ends(query_lens: list[int]) -> list[int]:
    return torch.tensor(query_lens).cumsum(0).tolist()


def test_a_metadata_type_with_no_registered_view_stops_the_step():
    class NotRegistered:
        pass

    assert not has_view(NotRegistered)
    with pytest.raises(NotImplementedError, match="no child view"):
        view_metadata(NotRegistered(), 0, 4, [0], [True])
    # Control: both types this model builds really are registered, so the raise
    # above is the module declining a type and not an unregistered environment.
    assert has_view(QSAIndexerMetadata) and has_view(Qwen4ExpQSAMetadata)


def test_a_builder_with_no_view_for_its_metadata_is_declined_before_it_builds():
    class UnviewedMetadata:
        pass

    class UnviewedBuilder:
        pass

    register_builder_view(UnviewedBuilder, UnviewedMetadata)
    try:
        assert not has_builder_view(UnviewedBuilder), (
            "a builder whose metadata has no view must be declined: building it "
            "just to throw the batch-wide fields away costs the step twice")
        # Control: the same builder once its metadata has a view.
        register_view(UnviewedMetadata, lambda *args: None)
        assert has_builder_view(UnviewedBuilder)
    finally:
        super_chunk_view._VIEWS.pop("UnviewedMetadata", None)
        super_chunk_view._BUILDER_KINDS.pop("UnviewedBuilder", None)


def test_both_builders_of_the_model_have_a_child_view():
    assert has_builder_view(QSAIndexerMetadataBuilder)
    assert has_builder_view(Qwen4ExpQSAMetadataBuilder)


@pytest.mark.parametrize("query_lens", [[3000, 1200], [1024, 1024, 1024], [4096, 1]])
@pytest.mark.parametrize("inner", [1024, 3200])
def test_every_field_that_spans_the_batchs_tokens_spans_the_childs(
    query_lens: list[int], inner: int
):
    meta, prefilling = _indexer_batch(query_lens)
    total = sum(query_lens)
    cut_fields = 0
    for lo, hi, rows, child in _children(meta, _cuts(total, inner), prefilling):
        for field in dataclasses.fields(meta):
            parent_value = getattr(meta, field.name)
            if not torch.is_tensor(parent_value) or parent_value.shape[0] != total:
                continue
            child_value = getattr(child, field.name)
            assert child_value.shape[0] == hi - lo, (
                f"{field.name} carries one row per token "
                f"({tuple(parent_value.shape)} for {total} tokens) but the child "
                f"of [{lo},{hi}) kept {tuple(child_value.shape)}: its kernel "
                f"indexes it from row {lo}")
            if field.name in RECOMPUTED:
                continue
            assert tuple(child_value.shape[1:]) == tuple(parent_value.shape[1:]), (
                f"{field.name} keeps {parent_value.shape[1:]} below the token "
                f"axis in the parent and {child_value.shape[1:]} in the child")
            assert torch.equal(child_value, parent_value[lo:hi]), (
                f"{field.name} is not the parent's rows {lo}:{hi}")
            cut_fields += 1
    assert cut_fields >= 3, (
        f"only {cut_fields} token-axis fields were cut: either the metadata lost "
        "fields or this test stopped looking at them")


def test_the_common_slot_mapping_of_a_child_is_the_childs_rows():
    """The one field a kernel reaches for by the child's own token index."""
    meta, prefilling = _indexer_batch([2400, 800])
    _lo, _hi, _rows, child = _children(meta, [(1024, 3200)], prefilling)[0]
    assert child.common_slot_mapping.shape == (3200 - 1024,)
    assert torch.equal(child.common_slot_mapping, meta.common_slot_mapping[1024:3200])
    assert child.common_slot_mapping.data_ptr() != meta.common_slot_mapping.data_ptr()


def test_a_field_the_batch_owns_is_shared_and_not_copied():
    meta, prefilling = _indexer_batch([2400, 800])
    _lo, _hi, _rows, child = _children(meta, [(1024, 3200)], prefilling)[0]
    assert (child.compress_ratio, child.storage_block_size) == (
        meta.compress_ratio, meta.storage_block_size)
    assert child.decode_query_len == meta.decode_query_len


def _fields_the_view_names(metadata) -> set[str]:
    # The keyword targets of the replace() call the registered view builds with.
    view = super_chunk_view._VIEWS[type(metadata).__name__]
    return set(re.findall(r"^\s+([a-z_0-9]+)=", inspect.getsource(view), re.M))


def _assert_every_field_is_accounted_for(metadata) -> None:
    cls = type(metadata)
    source = inspect.getsource(super_chunk_view._VIEWS[cls.__name__])
    for field in dataclasses.fields(cls):
        accounted = (
            _fields_the_view_names(metadata)
            | set(cls._request_valued)
            | set(cls._BATCH_OWNED)
        )
        assert field.name in accounted, (
            f"{cls.__name__}.{field.name} is named by no child view and declared "
            "neither request-valued nor batch-owned, so replace() hands the child "
            "the parent's value with nobody having decided that it may")
        value = getattr(metadata, field.name)
        if type(value).__name__ in super_chunk_view._VIEWS:
            assert field.name in _fields_the_view_names(metadata) and (
                "view_metadata(" in source), (
                f"{cls.__name__}.{field.name} is itself viewable metadata: naming "
                "it is not enough, the view has to cut it or its rows stay the "
                "parent's")


def test_the_inventory_accounts_for_every_field_of_both_metadata_types():
    """A field added after the views were written is the one way this design fails
    quietly, because replace() carries the parent's value into every child."""
    _assert_every_field_is_accounted_for(_indexer_batch([2400, 800])[0])
    _assert_every_field_is_accounted_for(_main_batch([3000, 1]))
    # Control: the sweep only passes because the declarations name those fields,
    # so dropping one is caught rather than inherited.
    with (
        patch.object(QSAIndexerMetadata, "_BATCH_OWNED", ("decode_query_len",)),
        pytest.raises(AssertionError, match="declared neither"),
    ):
        _assert_every_field_is_accounted_for(_indexer_batch([2400, 800])[0])


def test_a_childs_work_list_names_requests_the_child_can_look_up():
    """Its request column indexes arrays that are the child's, so it must hold a
    child row: a parent row number either misses the bound or selects another
    request's token range."""
    meta, prefilling = _indexer_batch([1024, 1024, 1024])
    meta.k_work_metadata = torch.tensor(
        [[r, g] for r in range(3) for g in (0, 1)], dtype=torch.int32)
    for _lo, _hi, rows, child in _children(meta, _cuts(3072, 1024), prefilling):
        named = child.k_work_metadata[:, 0]
        unaddressable = (named >= 0) & (named >= child.query_start_loc.numel() - 1)
        assert int(unaddressable.sum()) == 0, (
            f"a child over rows {rows} was told to look up request "
            f"{named[unaddressable].tolist()} in a "
            f"{child.query_start_loc.numel()}-entry query_start_loc")
    _lo, _hi, rows, child = _children(meta, [(1024, 2048)], prefilling)[0]
    assert rows == [1]
    assert child.k_work_metadata[:, 0].tolist() == [-1, -1, 0, 0, -1, -1], (
        "a child keeps the items its own rows own, re-based, and hands the rest to "
        "the sentinel the pass already skips")
    _lo, _hi, _rows, whole = _children(meta, [(0, 3072)], prefilling)[0]
    assert whole.k_work_metadata[:, 0].tolist() == [0, 0, 1, 1, 2, 2], (
        "control: a view of every row is the batch itself, so nothing moves")


@pytest.mark.parametrize("inner", (1024, 1600, 3200))
def test_a_child_rebases_every_field_whose_values_are_request_rows(inner: int):
    """The token-axis sweep reads an axis off a shape; this one reads the axes the
    metadata declares, because a request row shows up only in values."""
    query_lens = [1024, 1024, 1024]
    meta, prefilling = _indexer_batch(query_lens)
    num_reqs = meta.query_start_loc.numel() - 1
    for name in QSAIndexerMetadata._request_valued:
        field = getattr(meta, name)
        # A legal parent list: what this sweeps is the view's handling of the field,
        # not the builder's, so the parent has to name requests it really has.
        field[:, 0] = torch.arange(field.shape[0], dtype=field.dtype) % num_reqs
    assert QSAIndexerMetadata._request_valued, (
        "no field is declared request-valued: either the metadata lost the "
        "declaration or a kernel stopped indexing by request")
    parent = {
        name: getattr(meta, name).clone()
        for name in QSAIndexerMetadata._request_valued
    }
    for _lo, _hi, rows, child in _children(
            meta, _cuts(sum(query_lens), inner), prefilling):
        for name in QSAIndexerMetadata._request_valued:
            named = getattr(child, name)[:, 0]
            unaddressable = (named >= 0) & (named >= len(rows))
            assert int(unaddressable.sum()) == 0, (
                f"{name} of a child over rows {rows} still names parent requests "
                f"{sorted(set(named[unaddressable].tolist()))}: a view re-bases "
                "every field the metadata declares request-valued")
            expected = [
                rows.index(r) if r in rows else -1
                for r in parent[name][:, 0].tolist()
            ]
            assert named.tolist() == expected, (
                f"{name} of a child over rows {rows} is not the parent's list "
                "re-based item by item")
            assert torch.equal(getattr(child, name)[:, 1], parent[name][:, 1]), (
                f"{name}'s second column moved: only its first column names a "
                "request")


def test_the_main_metadata_keeps_the_steps_kernel_config_scalar():
    meta = _main_batch([3000, 1])
    qsl = torch.tensor([0, 3000, 3001], dtype=torch.int32)
    _lo, _hi, rows, child = _children(meta, [(3000, 3001)], [True, False], qsl)[0]
    assert rows == [1] and child.num_actual_tokens == 1
    assert child.max_query_len == meta.max_query_len > 1, (
        "the config scalar was narrowed to the child, so the children of one "
        "step no longer agree on which kernel config to launch")
    assert torch.equal(child.block_table, meta.block_table[[1]])
    assert torch.equal(child.slot_mapping, meta.slot_mapping[3000:3001])


@pytest.mark.parametrize("inner", [1024, 1600, 3200])
def test_the_children_tile_every_rows_rows_and_prefix(inner: int):
    query_lens = [2500, 300, 1900]
    contexts = [700, 0, 1300]
    meta, prefilling = _indexer_batch(query_lens, contexts)
    total = sum(query_lens)
    starts, ends = _starts(query_lens), _ends(query_lens)

    seen = dict.fromkeys(range(len(query_lens)), 0)
    for lo, hi, rows, child in _children(meta, _cuts(total, inner), prefilling):
        bounds = child.query_start_loc.tolist()
        assert bounds[0] == 0 and bounds[-1] == hi - lo, (
            f"the child of [{lo},{hi}) says {bounds[-1]} rows by its own "
            f"query_start_loc and {hi - lo} were scheduled")
        assert all(b > a for a, b in zip(bounds, bounds[1:])), (
            f"the child of [{lo},{hi}) carries an empty request row: {bounds}")
        assert rows == list(range(rows[0], rows[0] + len(rows))), (
            f"a window overlaps a non-contiguous run of rows: {rows}")
        rows_of_token = torch.tensor(
            [b - a for a, b in zip(bounds, bounds[1:])], dtype=torch.long)
        assert torch.equal(
            child.token_to_req,
            torch.repeat_interleave(
                torch.arange(len(rows), dtype=child.token_to_req.dtype),
                rows_of_token,
            ),
        ), (
            "the child's row index does not follow its own query_start_loc, so "
            "the block table it indexes no longer lines up")
        for position, r in enumerate(rows):
            rows_in_child = min(hi, ends[r]) - max(lo, starts[r])
            assert rows_in_child > 0, f"row {r} owns no token of [{lo},{hi})"
            assert int(child.seq_lens[position]) == (
                contexts[r] + min(hi, ends[r]) - starts[r]
            ), f"row {r} of [{lo},{hi}) claims the wrong prefix"
            assert int(child.seq_lens[position]) <= int(meta.seq_lens[r]), (
                f"row {r} of [{lo},{hi}) sees more context than the batch has")
            seen[r] += rows_in_child
    assert seen == dict(enumerate(query_lens)), (
        f"the children do not tile each request's rows: {seen} vs {query_lens}")


def test_a_childs_visible_bound_comes_from_the_childs_own_fields():
    meta, prefilling = _indexer_batch([3000, 1200], [1000, 4])
    _lo, _hi, _rows, child = _children(meta, [(2048, 3200)], prefilling)[0]
    rows_of_token = child.seq_lens[child.token_to_req.long()]
    assert torch.equal(
        child.visible_blocks,
        torch.minimum(child.logical_positions + 1, rows_of_token)
        // child.compress_ratio,
    ), (
        "the child's visible bound no longer follows from its own positions and "
        "prefix: one of the three was left at the batch's value")
    assert (child.visible_blocks * child.compress_ratio <= rows_of_token).all(), (
        "a query reaches a compressed group past its own prefix")
    assert not torch.equal(child.visible_blocks, meta.visible_blocks[2048:3200]), (
        "the child was handed the parent's visible bound: it was never "
        "recomputed for the child")


def test_a_padded_token_sees_no_compressed_group():
    meta, prefilling = _indexer_batch([2048], pad_tail=4)
    _lo, _hi, _rows, child = _children(meta, [(0, 2048)], prefilling)[0]
    assert (child.visible_blocks[-4:] == 0).all(), (
        "an unassigned logical position still points at compressed groups")
    assert child.visible_blocks[-5] > 0, (
        "the neighbour of the padding sees nothing either, so the check above "
        "cannot tell padding from an empty batch")


def test_a_child_without_the_batches_prefilling_flags_is_refused():
    meta, _flags = _indexer_batch([2048, 1024])
    with pytest.raises(ValueError, match="is_prefilling"):
        view_metadata(meta, 0, 1024, [0], None)
    # Control: the same rows with the flags, where row 1 is a decode: the split
    # cannot be inferred from lengths, so it has to come from the batch.
    _lo, _hi, rows, child = _children(meta, [(2048, 3072)], [True, False])[0]
    assert rows == [1]
    assert (child.num_prefills, child.num_decodes) == (0, 1)
    assert (child.num_prefill_tokens, child.num_decode_tokens) == (0, 1024)
    assert child.max_query_len == 1024 and child.max_seq_len == 1024


def test_a_row_the_window_does_not_reach_is_not_a_child_row():
    qsl = torch.tensor([0, 100, 300, 320], dtype=torch.int32)
    assert slice_request_rows(qsl, 0, 100) == [0]
    assert slice_request_rows(qsl, 120, 280) == [1]
    assert slice_request_rows(qsl, 300, 320) == [2]
    assert slice_request_rows(qsl, 120, 310) == [1, 2], (
        "a window that straddles a request boundary must carry both rows")
