# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whose request numbering a super-chunk band is told it has (needs CUDA).

A builder keeps one fixed-address request-index map per step so CUDA graph
addresses stay stable, and every build of a super-chunk step - each band, then the
whole step - filled it from row 0. The step is built last, so it decided what every
band read, and a band read the request numbers of the step's first rows rather than
its own. Measured 2026-12-09 on the committed tree: one 2048-row step holding a
500-row and a 1548-row request handed the band covering rows 1524-2048 - a single
request, so all zeros - the numbers 0 and 1, and that band's tables have one row.
A single-request step hides this completely, since its numbering is zeros
everywhere, which is why a long-prefill leak probe never saw it.

So the contract is that a build's own rows of a shared map, including the request
numbering, name rows no other build of the same step writes.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import VllmConfig
from vllm.models.deepseek_v4.compressor import CompressorMetadataBuilder
from vllm.models.deepseek_v4.sparse_mla import (
    DeepseekV4FlashMLAMetadataBuilder as V4SparseMLA,
)
from vllm.models.deepseek_v41.sparse_mla import (
    DeepseekV4SparseMLAMetadataBuilder as V41SparseMLA,
)
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.sparse_swa import (
    DeepseekSparseSWAMetadataBuilder,
)
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.worker.gpu.super_chunk_plan import narrow_common_attn_metadata

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the fill this checks is a Triton kernel"
)

# The shape that exposed it: two requests, so a band's numbering is not the
# step's numbering of the same number of rows.
REQUESTS = [500, 1548]
STEP_ROWS = sum(REQUESTS)
BANDS = [(0, 500), (500, 1524), (1524, STEP_ROWS)]
BLOCK = 256
WINDOW = 128
MAX_TOKENS = 4096
_CUDA = torch.device("cuda")


def _config() -> VllmConfig:
    """Real sub-configs: these builders read the token budget out of them, so a
    mock would drift from what the engine passes."""
    config = VllmConfig()
    config.scheduler_config.max_num_batched_tokens = MAX_TOKENS
    config.scheduler_config.max_num_seqs = 8
    config.attention_config.sparse_mla_prefill_workspace_factor = 5
    config.model_config = SimpleNamespace(
        max_model_len=8192,
        hf_config=SimpleNamespace(index_topk=512, sliding_window=WINDOW),
        hf_text_config=SimpleNamespace(index_topk=512, sliding_window=WINDOW),
    )
    return config


def _spec(ratio: int, head_size: int = 584) -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=head_size,
        dtype=torch.uint8,
        tokens_per_state=ratio,
        model_version="deepseek_v4",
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


def _numbering(md: CommonAttentionMetadata) -> torch.Tensor:
    """What rows a build of `md` is told which request they belong to, read off
    that metadata's own request boundaries the way the fill kernel reads them."""
    ends = md.query_start_loc_cpu[1:].to(torch.int32).cuda()
    return torch.bucketize(
        torch.arange(md.num_actual_tokens, device="cuda"), ends, right=True
    ).to(torch.int32)


def _map_of(metadata, attribute: str) -> torch.Tensor:
    value = getattr(metadata, attribute)
    assert value is not None, f"{type(metadata).__name__} carries no {attribute}"
    return value.to(torch.int32)


def _builders():
    return {
        "sparse_mla": (
            V4SparseMLA(_spec(4), ["model.layers.2.attn"], _config(), _CUDA),
            "req_id_per_token",
        ),
        "v41_sparse_mla": (
            V41SparseMLA(_spec(2), ["model.layers.1.attn"], _config(), _CUDA),
            "req_id_per_token",
        ),
        "sparse_swa": (
            DeepseekSparseSWAMetadataBuilder(
                _spec(1), ["model.layers.0.attn"], _config(), _CUDA
            ),
            "token_to_req_indices",
        ),
        "compressor": (
            CompressorMetadataBuilder(
                _spec(4), ["model.layers.2.attn.compress"], _config(), _CUDA
            ),
            "token_to_req_indices",
        ),
    }


def _build_bands_then_step(builder, step, attribute, forget_slice_row=False):
    """The order AttentionGroup.build_metadata uses: every band, then the step.

    Returns each band's map with the whole-step build made afterwards, which is
    the order that let the step overwrite the bands."""
    bands = []
    for lo, hi in BANDS:
        piece = narrow_common_attn_metadata(step, lo, hi)
        expected = _numbering(piece)
        if forget_slice_row:
            piece = piece.replace(super_chunk_slice_start=None)
            expected = _numbering(step)[: hi - lo]
        band = _map_of(builder.build(0, piece), attribute)
        assert band.shape == (hi - lo,)
        bands.append((band, expected))
    builder.build(0, step)
    return bands


def test_every_band_of_a_multi_request_step_keeps_its_own_request_numbering():
    for name, (builder, attribute) in _builders().items():
        step = _step()
        for (lo, hi), (band, expected) in zip(
            BANDS, _build_bands_then_step(builder, step, attribute)
        ):
            assert torch.equal(band, expected), (
                f"{name} band {lo}-{hi}: told rows belong to requests "
                f"{sorted(set(band.tolist()))} instead of "
                f"{sorted(set(expected.tolist()))}"
            )


def test_the_step_and_its_first_band_agree_on_request_numbering():
    for name, (builder, attribute) in _builders().items():
        step = _step()
        band = _build_bands_then_step(builder, step, attribute)[0][0]
        assert torch.equal(band, _numbering(step)[: BANDS[0][1]]), (
            f"{name}: the band that starts with the step no longer reads the "
            "step's numbering of those rows"
        )


def test_without_the_slice_row_two_builds_share_request_rows():
    """The control: drop the one piece of information that separates a band's build
    from the step's and the collision the other tests forbid is back, so their
    equality is not vacuous."""
    for name, (builder, attribute) in _builders().items():
        step = _step()
        band, step_rows_of_the_band = _build_bands_then_step(
            builder, step, attribute, forget_slice_row=True
        )[-1]
        assert torch.equal(band, step_rows_of_the_band), (
            f"{name}: with no slice row nothing pinned the map, so this control "
            "no longer reproduces the collision and the real test proves nothing"
        )
