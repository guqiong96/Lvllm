# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Does what one build stored survive the builds that come after it (needs CUDA).

A super-chunk step builds each band and then the whole step with the same builder
instance, and a builder keeps one fixed-address buffer so CUDA graph addresses stay
stable. The circular kpool tail slot map was filled from row 0 by every one of those
builds, so the whole-step build - which runs after the bands - overwrote what each
band had stored, and every band's tail writes were told to land in the step's rows.
Measured 2026-12-09 on the committed tree: with the map forced onto row 0, the two
bands that start partway into a request came back holding the step's slots.

So the contract is that a build's rows survive until its own forward runs.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import VllmConfig
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.indexer import KpoolTailMetadataBuilder
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.worker.gpu.super_chunk_plan import narrow_common_attn_metadata

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the fill this checks is a Triton kernel"
)

REQUESTS = [500, 1548]
STEP_ROWS = sum(REQUESTS)
BANDS = [(0, 500), (500, 1524), (1524, STEP_ROWS)]
BLOCK = 256
MAX_TOKENS = 4096
_CUDA = torch.device("cuda")


def _config() -> VllmConfig:
    """A real scheduler config: the builder reads its token budget out of it."""
    config = VllmConfig()
    config.scheduler_config.max_num_batched_tokens = MAX_TOKENS
    config.scheduler_config.max_num_seqs = 8
    config.model_config = SimpleNamespace(
        max_model_len=8192,
        hf_config=SimpleNamespace(index_topk=512, index_kpool=4),
        hf_text_config=SimpleNamespace(index_topk=512, index_kpool=4),
    )
    return config


def _builder() -> KpoolTailMetadataBuilder:
    return KpoolTailMetadataBuilder(
        MLAAttentionSpec(
            block_size=BLOCK,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.uint8,
            tokens_per_state=4,
            model_version="deepseek_v4",
        ),
        ["model.layers.2.attn.kpool"],
        _config(),
        _CUDA,
    )


def _step() -> CommonAttentionMetadata:
    ends = torch.tensor(REQUESTS).cumsum(0).tolist()
    qsl = torch.tensor([0] + ends, dtype=torch.int32)
    blocks = (STEP_ROWS + BLOCK) // BLOCK + 4
    return CommonAttentionMetadata(
        query_start_loc=qsl.cuda(),
        query_start_loc_cpu=qsl,
        num_reqs=len(REQUESTS),
        seq_lens=torch.tensor(REQUESTS, dtype=torch.int32, device="cuda"),
        seq_lens_cpu_upper_bound=torch.tensor(REQUESTS, dtype=torch.int32),
        num_actual_tokens=STEP_ROWS,
        max_query_len=max(REQUESTS),
        max_seq_len=STEP_ROWS,
        block_table_tensor=torch.arange(
            len(REQUESTS) * blocks, dtype=torch.int32, device="cuda"
        ).reshape(len(REQUESTS), blocks),
        slot_mapping=torch.arange(STEP_ROWS, dtype=torch.int64, device="cuda"),
        positions=torch.arange(STEP_ROWS, dtype=torch.int64, device="cuda"),
        is_prefilling=torch.tensor([True] * len(REQUESTS), device="cuda"),
    )


def _build_bands_then_step(builder, step, forget_slice_row=False):
    """The order AttentionGroup.build_metadata uses: every band, holding its rows
    rather than a copy of them, and then the whole step."""
    held = []
    for lo, hi in BANDS:
        piece = narrow_common_attn_metadata(step, lo, hi)
        if forget_slice_row:
            piece = piece.replace(super_chunk_slice_start=None)
        held.append(builder.build(0, piece).slot_mapping)
    step_rows = builder.build(0, step).slot_mapping.clone()
    return held, step_rows


def test_a_bands_rows_survive_the_whole_step_build_that_comes_after_it():
    step = _step()
    builder = _builder()
    held, _step_rows = _build_bands_then_step(builder, step)
    for (lo, hi), rows in zip(BANDS, held):
        assert rows.numel() == hi - lo, f"band {lo}-{hi}: {rows.numel()} rows"
        after = rows.clone()
        reference = (
            _builder().build(0, narrow_common_attn_metadata(step, lo, hi)).slot_mapping
        )
        assert torch.equal(after, reference), (
            f"band {lo}-{hi}: the whole-step build left its own slots "
            f"{after[3:6].tolist()} where this band had stored "
            f"{reference[3:6].tolist()}"
        )


def test_a_bands_rows_are_not_the_steps_rows():
    """A map nobody filled would survive anything, so show the bands hold answers of
    their own before trusting the test above."""
    step = _step()
    held, step_rows = _build_bands_then_step(_builder(), step)
    differs = sum(
        1 for rows in held[1:] if not torch.equal(rows, step_rows[: rows.numel()])
    )
    assert differs == len(BANDS) - 1, (
        "every band's tail map equalled the step's prefix, so nothing here was "
        "actually being filled"
    )


def test_with_every_build_on_row_zero_the_step_overwrites_the_bands():
    """The control: drop the one piece of information that separates a band's build
    from the step's and the collision the other tests forbid is back, so their
    equality is not vacuous."""
    step = _step()
    held, step_rows = _build_bands_then_step(
        _builder(), step, forget_slice_row=True
    )
    for (lo, hi), rows in zip(BANDS[1:], held[1:]):
        assert torch.equal(rows, step_rows[: rows.numel()]), (
            f"band {lo}-{hi}: with no slice row nothing pinned the map, so this "
            "control no longer reproduces the collision and the real test is void"
        )
