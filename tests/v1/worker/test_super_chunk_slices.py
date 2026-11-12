# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-slice row accounting for super-chunk forwards (CPU only).

A super-chunk step hands each layer the whole batch while storing one metadata
per slice, so every component that walks the slices has to ask each metadata how
many rows it covers. Metadata types do not agree on the attribute, and the
indexer stitches per-slice outputs back into full-width buffers. Both were
found by booting DeepSeek-V4-Flash 0731 on 2026-11-12, which surfaced them one
attribute at a time.
"""

import pytest
import torch

from vllm.forward_context import slice_token_count
from vllm.models.deepseek_v4.attention import DeepseekV4Indexer


class _ReportsCount:
    num_actual_tokens = 7


class _ReportsStarts:
    query_start_loc = torch.tensor([0, 3, 11], dtype=torch.int32)


class _ReportsSlots:
    slot_mapping = torch.zeros(5, dtype=torch.int64)


class _ReportsPhases:
    num_decode_tokens = 4
    num_prefill_tokens = 6


class _ReportsNothing:
    pass


@pytest.mark.parametrize(
    ("metadata", "rows"),
    [
        (_ReportsCount(), 7),
        (_ReportsStarts(), 11),
        (_ReportsSlots(), 5),
        (_ReportsPhases(), 10),
    ],
)
def test_slice_token_count_reads_every_metadata_flavour(metadata, rows):
    assert slice_token_count(metadata) == rows


def test_slice_token_count_refuses_silent_metadata():
    """Guessing zero rows would drop a slice from every offset."""
    with pytest.raises(AttributeError, match="does not report how many rows"):
        slice_token_count(_ReportsNothing())


def _slice_outputs(rows: list[int]):
    total = sum(rows)
    q = torch.arange(total * 2 * 4, dtype=torch.float32).reshape(total, 2, 4)
    scale = torch.arange(total * 2, dtype=torch.uint8).reshape(total, 2)
    weights = torch.arange(total * 2, dtype=torch.float32).reshape(total, 2)
    outs, offset = [], 0
    for n in rows:
        outs.append(
            (q[offset : offset + n], scale[offset : offset + n], weights[offset : offset + n])
        )
        offset += n
    return total, q, scale, weights, outs


def test_stitch_restores_row_order():
    total, q, scale, weights, outs = _slice_outputs([2, 3, 4])
    out_q, out_scale, out_weights = DeepseekV4Indexer._stitch(outs, total)
    assert torch.equal(out_q, q)
    assert torch.equal(out_scale, scale)
    assert torch.equal(out_weights, weights)


def test_stitch_is_order_sensitive():
    """Control: the same slices in another order must not compare equal."""
    total, q, _, _, outs = _slice_outputs([2, 3, 4])
    out_q, _, _ = DeepseekV4Indexer._stitch([outs[1], outs[0], outs[2]], total)
    assert not torch.equal(out_q, q)


def test_stitch_keeps_the_short_context_answer_empty():
    assert DeepseekV4Indexer._stitch([(None, None, None)] * 2, 6) == (None, None, None)


def test_stitch_rejects_a_partly_short_batch():
    """The short-context shortcut is a batch-wide decision; a batch where only
    some slices took it means the decision was made per slice by mistake."""
    _, _, _, _, outs = _slice_outputs([2, 3])
    with pytest.raises(AssertionError, match="short-context"):
        DeepseekV4Indexer._stitch([(None, None, None), outs[0]], 5)
