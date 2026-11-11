# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram staging width has to follow the forward width, not the inner chunk.

There was no gate here at all before this file: the only guard was the runtime
assert inside the lookup, which fires on the first wide prefill, i.e. after the
model is already loaded.

With the super-chunk on (LK_GPU_PREFILL_SUB_M > --max-num-batched-tokens) the
scheduler admits SUB_M tokens per step and the model runner sizes every
token-axis buffer at max(inner, SUB_M). The Engram staging rows are such a
buffer, and sizing them at the scheduler's max_num_batched_tokens alone made the
first prefill wider than the inner chunk abort on the lookup's
"engram staging buffer too small" assert (measured 2026-11-11, 2x5060 Ti:
inner 1024, SUB_M 8192).
"""

from vllm.models.deepseek_v41.common import engram as common


def test_super_chunk_widens_the_staging(monkeypatch):
    monkeypatch.setattr(common, "get_super_chunk_size", lambda: 8192)
    assert common._staging_capacity(1024) == 8192


def test_inner_chunk_is_the_width_without_the_super_chunk(monkeypatch):
    # Controls: the capacity must track the wider of the two, never the smaller.
    monkeypatch.setattr(common, "get_super_chunk_size", lambda: 0)
    assert common._staging_capacity(1024) == 1024
    monkeypatch.setattr(common, "get_super_chunk_size", lambda: 512)
    assert common._staging_capacity(1024) == 1024
    # Control inside the same call: with the inner chunk wider, SUB_M must not
    # shrink the buffer below what the scheduler can hand over.
    monkeypatch.setattr(common, "get_super_chunk_size", lambda: 512)
    assert common._staging_capacity(4096) == 4096
