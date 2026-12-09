# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How many rows the compressed slot map must hold (needs CUDA).

A super-chunk forward carries ``max(inner, LK_GPU_PREFILL_SUB_M)`` rows, and the
one expression for that width is ``get_forward_token_width``. This builder is the
copy of the DeepSeek-V4.0 builder, and the copy kept the inner width: measured
2026-12-09 on DeepSeek-V4.1-Flash / 2x3090, the first request of 4221 rows died
in its own build with

    ValueError: the compressed slot map holds 1024 rows for a stage that
    writes 4221; size the buffer for the widest step

The request-index map of the same builder was sized the same way and did NOT
raise, because the SWA builder -- which does read the width from that expression
-- had already cached the map on the step's metadata. So the check here is on
rows and values, not on whether a build survives.
"""

import pytest
import torch

from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.worker.gpu.super_chunk_plan import narrow_common_attn_metadata
from vllm.models.deepseek_v41.sparse_mla import (
    DeepseekV4SparseMLAMetadataBuilder,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the map this checks is filled on device"
)

INNER = 1024
SUB_M = 8192
# The row count the engine died at, and any row count only a super-chunk step
# can reach: past the inner cut, inside SUB_M.
WIDE = 4221
BLOCK = 64
RATIO = 2


@pytest.fixture
def tier_on(monkeypatch):
    """The GPU-prefill tier, armed the way a recipe arms it."""
    monkeypatch.setenv("LK_MOE_HYBRID_ENABLED", "1")
    monkeypatch.setenv("LK_GPU_PREFILL_MIN_TOKENS", str(INNER))
    monkeypatch.setenv("LK_GPU_PREFILL_SUB_M", str(SUB_M))


class _Config:
    class model_config:
        max_model_len = 262144

        class hf_config:
            index_topk = 512
            sliding_window = 128

    class scheduler_config:
        max_num_batched_tokens = INNER
        max_num_seqs = 2

    class parallel_config:
        prefill_context_parallel_size = 1
        decode_context_parallel_size = 1

    speculative_config = None


def _builder() -> DeepseekV4SparseMLAMetadataBuilder:
    spec = MLAAttentionSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        tokens_per_state=RATIO,
    )
    return DeepseekV4SparseMLAMetadataBuilder(
        spec, ["model.layers.2.attn"], _Config(), torch.device("cuda")
    )


def _step(rows: int) -> CommonAttentionMetadata:
    qsl = torch.tensor([0, rows], dtype=torch.int32)
    blocks = (rows + BLOCK * RATIO) // BLOCK + 4
    return CommonAttentionMetadata(
        query_start_loc=qsl.cuda(),
        query_start_loc_cpu=qsl,
        seq_lens=torch.tensor([rows], dtype=torch.int32, device="cuda"),
        num_reqs=1,
        num_actual_tokens=rows,
        max_query_len=rows,
        max_seq_len=rows,
        block_table_tensor=torch.arange(
            blocks, dtype=torch.int32, device="cuda"
        ).reshape(1, blocks),
        slot_mapping=torch.arange(rows, dtype=torch.int64, device="cuda"),
        positions=torch.arange(rows, dtype=torch.int64, device="cuda"),
        is_prefilling=torch.tensor([True], device="cuda"),
        seq_lens_cpu_upper_bound=torch.tensor([rows], dtype=torch.int32),
    )


def test_the_builder_sizes_its_map_for_the_widest_step(tier_on):
    builder = _builder()
    assert builder._compressed_slot_step_rows >= SUB_M, (
        f"the compressed slot map is sized for {builder._compressed_slot_step_rows} "
        f"rows, but a super-chunk step carries {SUB_M}"
    )
    assert builder._req_id_step_rows >= SUB_M, (
        f"the request-index map is sized for {builder._req_id_step_rows} rows, "
        f"but a super-chunk step carries {SUB_M}"
    )


def test_a_wide_steps_map_has_a_row_for_every_token(tier_on):
    """The shape that killed the boot: more rows than the inner cut."""
    builder, step = _builder(), _step(WIDE)
    step._token_to_req_indices_cache = None
    metadata = builder.build(0, step)
    assert metadata.slot_mapping.shape[0] == WIDE, (
        f"a {WIDE}-row step got {metadata.slot_mapping.shape[0]} rows of slot map"
    )


def test_a_slices_map_rows_are_the_steps_rows_for_the_same_tokens(tier_on):
    """The values, not just the count: a band's rows must be the step's rows for
    the same tokens, whichever build wrote last."""
    builder, step = _builder(), _step(WIDE)
    step._token_to_req_indices_cache = None
    parent = builder.build(0, step).slot_mapping
    lo = SUB_M // 2  # a band that starts past the inner cut
    hi = WIDE
    step._token_to_req_indices_cache = None
    band = builder.build(0, narrow_common_attn_metadata(step, lo, hi)).slot_mapping
    assert band.shape[0] == hi - lo, (
        f"band {lo}:{hi} got {band.shape[0]} rows for {hi - lo} tokens"
    )
    assert torch.equal(band, parent[lo:hi]), (
        f"band {lo}:{hi} was handed {band[:4].tolist()}..{band[-3:].tolist()} "
        f"where the step has {parent[lo:lo + 4].tolist()}..{parent[hi - 3:hi].tolist()}"
    )


def test_a_map_sized_by_the_inner_width_is_rejected(tier_on):
    """The control: give the builder the rows it used to ask for and the same
    step must be refused, so the two tests above are not vacuous."""
    from vllm.v1.attention.backend import super_chunk_buffer_rows

    builder = _builder()
    builder._compressed_slot_step_rows = INNER
    builder.compressed_slot_mapping_buffer = torch.empty(
        super_chunk_buffer_rows(INNER, torch.int64),
        dtype=torch.int64,
        device="cuda",
    )
    step = _step(WIDE)
    step._token_to_req_indices_cache = None
    with pytest.raises(ValueError, match="size the buffer for the widest step"):
        builder.build(0, step)
