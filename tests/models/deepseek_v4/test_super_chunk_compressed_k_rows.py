"""Which compressed rows each build of a super-chunk step writes (needs CUDA).

One super-chunk step builds every band and then the whole step with the same builder
instance, and a builder keeps one fixed-address compressed-K slot map so CUDA graph
addresses stay stable. Every build wrote rows [0, n) of it, so the last writer - the
whole-step build, which runs after the bands - decided what every band stored to: each
band wrote into the first band's groups. Measured 2026-12-09 on DeepSeek-V4-Flash /
2x5060Ti, one 2730-row step handed every band the same destination slot, 5568, the
first group's, so groups past the first band's 256 held nothing at all; a step cut into
1024-row bands, where every band is the first, was coherent. The first compressed layer
is layer 2 (compress_ratios = [0, 0, 4, ...]), and its output began to differ between
two step widths at exactly row 1024 - the first band cut.

So the contract is that a band's destinations live on rows no other build of the same
step writes, in every builder that keeps such a buffer.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import VllmConfig
from vllm.models.deepseek_v4.sparse_mla import (
    DeepseekV4FlashMLAMetadataBuilder as V4SparseMLA,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.indexer_metadata import (
    AmpereIndexerMetadataBuilder,
)
from vllm.models.deepseek_v41.sparse_mla import (
    DeepseekV4SparseMLAMetadataBuilder as V41SparseMLA,
)
from vllm.models.kimi_k3.common.dsa_cache import KimiK3IndexerMetadataBuilder
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadataBuilder
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.worker.gpu.super_chunk_plan import narrow_common_attn_metadata

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the fill this checks is a Triton kernel"
)

INNER = 1024
STEP_ROWS = 2730  # inner + inner + 682, the step that lost the cache
RATIO = 4
BLOCK = 256  # the compressed cache's block, in tokens: 64 groups
GROUPS_PER_BLOCK = BLOCK // RATIO
MAX_TOKENS = 4096


def _config() -> VllmConfig:
    """Real sub-configs: these builders read the token budget and the parallel
    widths out of them, so a mock would drift from what the engine passes."""
    config = VllmConfig()
    config.scheduler_config.max_num_batched_tokens = MAX_TOKENS
    config.scheduler_config.max_num_seqs = 8
    config.attention_config.sparse_mla_prefill_workspace_factor = 5
    config.model_config = SimpleNamespace(
        max_model_len=8192,
        hf_config=SimpleNamespace(index_topk=512),
        hf_text_config=SimpleNamespace(index_topk=512),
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


def _sparse_mla() -> V4SparseMLA:
    return V4SparseMLA(_spec(RATIO), ["model.layers.2.attn"], _config(), _CUDA)


def _indexer(builder):
    def build():
        return builder(
            _spec(RATIO, 128),
            ["model.layers.2.attn.indexer"],
            _config(),
            _CUDA,
            block_table_width=BLOCK // RATIO,
        )

    return build


_CUDA = torch.device("cuda")


def _v41_sparse_mla() -> V41SparseMLA:
    return V41SparseMLA(_spec(2), ["model.layers.1.attn"], _config(), _CUDA)


def _kimi() -> KimiK3IndexerMetadataBuilder:
    return KimiK3IndexerMetadataBuilder(
        _spec(1, 128),
        ["model.layers.2.attn.indexer"],
        _config(),
        _CUDA,
        block_table_width=BLOCK,
    )


def _step(rows: int = STEP_ROWS) -> CommonAttentionMetadata:
    qsl = torch.tensor([0, rows], dtype=torch.int32)
    blocks = (rows + BLOCK) // BLOCK + 4
    return CommonAttentionMetadata(
        query_start_loc=qsl.cuda(),
        query_start_loc_cpu=qsl,
        seq_lens=torch.tensor([rows], dtype=torch.int32, device="cuda"),
        num_reqs=1,
        num_actual_tokens=rows,
        max_query_len=rows,
        max_seq_len=rows,
        block_table_tensor=torch.arange(blocks, dtype=torch.int32, device="cuda").reshape(
            1, blocks
        ),
        slot_mapping=torch.arange(rows, dtype=torch.int64, device="cuda"),
        positions=torch.arange(rows, dtype=torch.int64, device="cuda"),
        is_prefilling=torch.tensor([True], device="cuda"),
        seq_lens_cpu_upper_bound=torch.tensor([rows], dtype=torch.int32),
    )


def _destinations(lo: int, hi: int, ratio: int = RATIO) -> torch.Tensor:
    """What the fill owes rows [lo, hi): PAD except at a group's last token, where it
    owes that group's slot."""
    positions = torch.arange(lo, hi, dtype=torch.int64)
    group = (positions + 1) // ratio - 1
    per_block = BLOCK // ratio
    slot = (group // per_block) * per_block + group % per_block
    return torch.where(
        (positions + 1) % ratio == 0, slot, torch.full_like(slot, -1)
    ).cuda()


def _build_bands_then_step(builder, step, ratio=RATIO, forget=False):
    """The order AttentionGroup.build_metadata uses: every band, then the step."""
    bands = []
    for lo in range(0, STEP_ROWS, INNER):
        hi = min(lo + INNER, STEP_ROWS)
        piece = narrow_common_attn_metadata(step, lo, hi)
        if forget:
            piece = piece.replace(super_chunk_slice_start=None)
        bands.append(builder.build(0, piece))
    return bands, builder.build(0, step)


def _builders():
    return {
        "sparse_mla": (_sparse_mla(), RATIO),
        "indexer": (_indexer(DeepseekV32IndexerMetadataBuilder)(), RATIO),
        "v41_sparse_mla": (_v41_sparse_mla(), 2),
        "ampere_indexer": (_indexer(AmpereIndexerMetadataBuilder)(), RATIO),
        "kimi_indexer": (_kimi(), 1),
    }


def test_every_band_of_a_wide_step_keeps_its_own_compressed_rows():
    for name, (builder, ratio) in _builders().items():
        bands, _parent = _build_bands_then_step(builder, _step(), ratio)
        assert len(bands) == 3, f"{name}: expected 3 bands, got {len(bands)}"
        for index, lo in enumerate(range(0, STEP_ROWS, INNER)):
            hi = min(lo + INNER, STEP_ROWS)
            got = bands[index].slot_mapping.to(torch.int64)
            assert got.shape == (hi - lo,), f"{name} band {index}: {tuple(got.shape)}"
            want = _destinations(lo, hi, ratio)
            assert torch.equal(got, want), (
                f"{name}: band {index} (step rows {lo}:{hi}) was told to store into "
                f"slots {got[3:7].tolist()} instead of {want[3:7].tolist()}"
            )


def test_the_first_band_of_a_wide_step_and_a_narrow_step_agree():
    """The rows the narrow geometry already got right must not move."""
    for name, (builder, ratio) in _builders().items():
        bands, parent = _build_bands_then_step(builder, _step(), ratio)
        assert torch.equal(
            bands[0].slot_mapping.to(torch.int64),
            parent.slot_mapping.to(torch.int64)[:INNER],
        ), name


def test_without_the_slice_row_two_builds_write_the_same_compressed_rows():
    """The control: drop the one piece of information that separates a band's build
    from the step's and the collision the first test forbids is back, so that test's
    equality is not vacuous."""
    for name, (builder, ratio) in _builders().items():
        bands, _parent = _build_bands_then_step(builder, _step(), ratio, forget=True)
        assert torch.equal(
            bands[1].slot_mapping.to(torch.int64), _destinations(0, INNER, ratio)
        ), f"{name}: with no slice row nothing pinned the addressing"
