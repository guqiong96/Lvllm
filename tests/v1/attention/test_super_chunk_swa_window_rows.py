# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What window rows a super-chunk slice is left holding (needs CUDA).

One super-chunk step builds each band and then the whole step with the same
``DeepseekSparseSWAMetadataBuilder``, and that builder keeps one fixed-address
array per step. Every one of those builds used to write rows ``[0, n)`` of the
same array, so the last writer -- the whole-step build, which runs after the
slices -- decided what every band's attention read: each band saw whole-step
window lengths. Measured 2026-12-08 on DeepSeek-V4-Flash / 2x5060Ti, a 1280-token
prompt (inner + 256) came back as garbage from row 1 on: the two SWA-only layers
launched with whole-step window lengths and wrote no output row at all, while a
1020-row single-band step of the same prompt was coherent.

So the contract is that a slice's own values live on rows no other build of the
same step touches.
"""

import pytest
import torch

from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.sparse_swa import (
    DeepseekSparseSWAMetadataBuilder,
)
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.worker.gpu.super_chunk_plan import narrow_common_attn_metadata

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the fill this checks is a Triton kernel"
)

INNER = 1024
PROMPT = INNER + 256  # the shape that produced garbage tokens
WINDOW = 128
BLOCK = 64
MAX_TOKENS = 4096


class _Config:
    class model_config:
        max_model_len = 8192

        class hf_config:
            sliding_window = WINDOW

    class scheduler_config:
        max_num_batched_tokens = MAX_TOKENS
        max_num_seqs = 8

    speculative_config = None


def _builder() -> DeepseekSparseSWAMetadataBuilder:
    spec = MLAAttentionSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=584,
        dtype=torch.uint8,
        tokens_per_state=1,
    )
    return DeepseekSparseSWAMetadataBuilder(
        spec, ["model.layers.0.attn"], _Config(), torch.device("cuda")
    )


def _step() -> CommonAttentionMetadata:
    qsl = torch.tensor([0, PROMPT], dtype=torch.int32)
    blocks = (PROMPT + MAX_TOKENS) // BLOCK + 4
    return CommonAttentionMetadata(
        query_start_loc=qsl.cuda(),
        query_start_loc_cpu=qsl,
        seq_lens=torch.tensor([PROMPT], dtype=torch.int32, device="cuda"),
        num_reqs=1,
        num_actual_tokens=PROMPT,
        max_query_len=PROMPT,
        max_seq_len=PROMPT,
        block_table_tensor=torch.arange(
            blocks, dtype=torch.int32, device="cuda"
        ).reshape(1, blocks),
        slot_mapping=torch.arange(PROMPT, dtype=torch.int64, device="cuda"),
        positions=torch.arange(PROMPT, dtype=torch.int64, device="cuda"),
        is_prefilling=torch.tensor([True], device="cuda"),
        seq_lens_cpu_upper_bound=torch.tensor([PROMPT], dtype=torch.int32),
    )


def _window_lens(lo: int, hi: int) -> torch.Tensor:
    """What the fill owes rows [lo, hi) of the step: the window ends at the token."""
    return torch.clamp(torch.arange(lo, hi) + 1, max=WINDOW).to(torch.int32)


def _build_slices_then_step(builder, step, forget_slice_row: bool = False):
    """The order AttentionGroup.build_metadata uses: every slice, then the step."""
    bands = []
    for lo in range(0, PROMPT, INNER):
        hi = min(lo + INNER, PROMPT)
        piece = narrow_common_attn_metadata(step, lo, hi)
        if forget_slice_row:
            piece = piece.replace(super_chunk_slice_start=None)
        bands.append(builder.build(0, piece))
    return bands, builder.build(0, step)


def test_a_slice_keeps_its_own_window_rows_after_the_step_is_built():
    builder, step = _builder(), _step()
    bands, _parent = _build_slices_then_step(builder, step)
    assert len(bands) == 2, f"expected 2 bands for {PROMPT} rows, got {len(bands)}"
    for index, lo in enumerate(range(0, PROMPT, INNER)):
        hi = min(lo + INNER, PROMPT)
        got = bands[index].prefill_swa_lens.to(torch.int32)
        assert got.shape == (hi - lo,)
        assert torch.equal(got, _window_lens(lo, hi).cuda()), (
            f"band {index} (step rows {lo}:{hi}) was handed window lengths "
            f"{got[:4].tolist()}..{got[-3:].tolist()} instead of "
            f"{_window_lens(lo, hi)[:4].tolist()}..{_window_lens(lo, hi)[-3:].tolist()}"
        )


def test_a_slices_window_indices_are_the_steps_rows_for_the_same_tokens():
    """The fill output depends on the absolute position only, which is what makes
    one shared output array safe for the fill; the slice's own values are not."""
    builder, step = _builder(), _step()
    bands, parent = _build_slices_then_step(builder, step)
    band = bands[1].prefill_swa_indices
    assert band.shape == parent.prefill_swa_indices[INNER:PROMPT].shape
    assert torch.equal(band, parent.prefill_swa_indices[INNER:PROMPT])


def test_without_the_slice_row_two_builds_write_the_same_window_rows():
    """The control: drop the one piece of information that separates a slice's
    build from the step's and the collision the first test forbids is back, so
    that test's equality is not vacuous."""
    builder, step = _builder(), _step()
    bands, _parent = _build_slices_then_step(builder, step, forget_slice_row=True)
    collided = torch.equal(
        bands[1].prefill_swa_lens.to(torch.int32),
        _window_lens(0, PROMPT - INNER).cuda(),
    )
    assert collided, (
        "with no slice row, band 1 should have ended up reading the step's rows "
        "0:256; it did not, so nothing here pins the addressing"
    )
