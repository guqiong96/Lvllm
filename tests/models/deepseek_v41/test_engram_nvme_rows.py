# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline gate: Engram rows served from a checkpoint shard equal the table.

The store is built against a checkpoint this test writes, so it needs no model
download, and every claim comes with a control that must disagree: an id
pointing at another row, a shard offset that moved, and an output buffer that
arrived dirty.
"""

import json
import os

import pytest

import torch

from vllm.models.deepseek_v41.common import engram as common
from vllm.models.deepseek_v41.nvidia.engram_nvme import NvmeEngramStore, _header

ROWS = 1024
DIM = 256
BLOCK = 32
LAYER = 3


def _write_checkpoint(root, *, rows=ROWS, dim=DIM, seed=0):
    """A one-shard checkpoint whose rows are distinguishable by construction."""
    from safetensors.torch import save_file

    generator = torch.Generator(device="cpu").manual_seed(seed)
    payload = torch.randint(
        1, 120, (rows, dim), dtype=torch.int32, generator=generator
    ).to(torch.uint8).view(torch.float8_e4m3fn)
    # Exponents near 127 keep the products inside BF16's normal range; the
    # first block of every row is byte 0, the e8m0 value with no zero.
    scales = torch.randint(
        120, 136, (rows, dim // BLOCK), dtype=torch.int32, generator=generator
    ).to(torch.uint8)
    scales[:, 0] = 0
    scales = scales.view(torch.float8_e8m0fnu)
    save_file(
        {
            f"layers.{LAYER}.engram.embed.weight": payload,
            f"layers.{LAYER}.engram.embed.scale": scales,
        },
        str(root / "model-00001-of-00001.safetensors"),
    )
    (root / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": payload.numel() + scales.numel()},
                "weight_map": {
                    f"layers.{LAYER}.engram.embed.weight": (
                        "model-00001-of-00001.safetensors"
                    ),
                    f"layers.{LAYER}.engram.embed.scale": (
                        "model-00001-of-00001.safetensors"
                    ),
                },
            }
        )
    )
    return payload, scales


def _expected(payload, scales, ids):
    """The BF16 rows the table says, computed without the store."""
    values = payload.float()
    exponents = scales.view(torch.uint8).to(torch.int32)
    # e8m0 has no zero: exponent byte 0 is 2**-127, so no row collapses to 0.
    scale = torch.where(
        exponents == 0,
        torch.tensor(2.0**-127, dtype=torch.float32),
        (exponents << 23).view(torch.float32),
    )
    table = values * scale.repeat_interleave(BLOCK, dim=1)
    return table[ids.cpu().long()].to(device="cuda", dtype=torch.bfloat16)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("engram_nvme")
    payload, scales = _write_checkpoint(root)
    return str(root), payload, scales


def _store(root, *, row_start=0, shard_rows=ROWS):
    return NvmeEngramStore(
        root,
        LAYER,
        ROWS,
        DIM,
        BLOCK,
        1 << 20,
        1 << 20,
        row_start=row_start,
        shard_rows=shard_rows,
    )


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the filler serves rows onto a CUDA stream"
)


@requires_cuda
def test_served_rows_equal_the_table(checkpoint):
    root, payload, scales = checkpoint
    store = _store(root)
    ids = torch.arange(0, ROWS, 7, dtype=torch.int64, device="cuda")
    out = torch.full((ids.numel(), DIM), float("nan"), dtype=torch.bfloat16, device="cuda")
    store.lookup(ids, out)
    torch.cuda.synchronize()
    assert not torch.isnan(out.float()).any(), "rows the store never wrote"
    torch.testing.assert_close(out, _expected(payload, scales, ids), rtol=0, atol=0)


@requires_cuda
def test_an_id_of_another_row_reads_another_row(checkpoint):
    root, payload, scales = checkpoint
    store = _store(root)
    ids = torch.arange(0, 64, dtype=torch.int64, device="cuda")
    right = torch.empty((ids.numel(), DIM), dtype=torch.bfloat16, device="cuda")
    store.lookup(ids, right)
    shifted = torch.empty_like(right)
    store.lookup(ids + 1, shifted)
    torch.cuda.synchronize()
    assert not torch.equal(right, shifted), (
        "one row later returned the same bytes: the id never reached the offset"
    )
    assert torch.equal(right[1:], shifted[:-1]), (
        "the same global row read twice disagreed between the two calls"
    )


@requires_cuda
def test_ids_outside_the_shard_yield_zero_rows(checkpoint):
    root, payload, scales = checkpoint
    store = _store(root, row_start=0, shard_rows=ROWS // 2)
    ids = torch.tensor([ROWS // 2 - 1, ROWS // 2, ROWS - 1, -1], dtype=torch.int64)
    out = torch.full((4, DIM), 7.0, dtype=torch.bfloat16, device="cuda")
    store.lookup(ids.cuda(), out)
    torch.cuda.synchronize()
    assert torch.count_nonzero(out[1:]) == 0, "an id outside the shard served a row"
    assert torch.count_nonzero(out[0]) > 0, "the last row inside the shard is empty"


@requires_cuda
def test_a_row_that_never_lands_is_loud(tmp_path):
    """A short read must not become silence: the bytes for that row are absent."""
    root = tmp_path / "cut"
    root.mkdir()
    _write_checkpoint(root)
    store = _store(str(root))
    shard = root / "model-00001-of-00001.safetensors"
    with shard.open("rb") as source:
        _, data_base = _header(source, shard.stat().st_size)
    whole = shard.stat().st_size
    # The store holds the descriptor, so from here a later row short-reads.
    os.truncate(shard, data_base + (ROWS // 2) * DIM)
    ids = torch.arange(ROWS // 2, ROWS // 2 + 8, dtype=torch.int64, device="cuda")
    out = torch.empty((8, DIM), dtype=torch.bfloat16, device="cuda")
    try:
        with pytest.raises(RuntimeError, match="gather fault"):
            for _ in range(64):
                store.lookup(ids, out)
        # Control: the same ids on an intact shard stay silent.
        os.truncate(shard, whole)
        for _ in range(64):
            store.lookup(ids, out)
    finally:
        os.truncate(shard, whole)


class _Recorder:
    """A row source that only records what it was asked for."""

    def __init__(self) -> None:
        self.looked: list[tuple] = []
        self.finished = 0

    def lookup(self, ids, out) -> None:
        self.looked.append((ids, out))

    def finish_load(self) -> None:
        self.finished += 1


NUM_EMBEDDINGS = 4096
SEAM_DIM = 128
HEAD_SIZES = (1024, 1024, 1024, 1024)


@pytest.fixture()
def seam(monkeypatch):
    monkeypatch.setattr(common, "get_engram_dp_size", lambda: 1)
    monkeypatch.setattr(common, "is_uva_available", lambda: True)
    monkeypatch.setattr(common, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(common, "get_tensor_model_parallel_rank", lambda: 0)


def _build(**kwargs):
    with torch.device("cuda"):
        return common.ParallelEngramEmbedding(
            NUM_EMBEDDINGS, SEAM_DIM, HEAD_SIZES, block_size=32, **kwargs
        )


@requires_cuda
def test_a_row_source_gets_the_layer_own_split(seam):
    seen = []

    def source(row_start, shard_rows, block):
        seen.append((row_start, shard_rows, block))
        return _Recorder()

    emb = _build(row_source=source)
    assert seen == [(emb.vocab_start_idx, emb.part_num_embeddings, 32)], (
        "the row source was handed a split of its own instead of the layer's"
    )
    assert emb.weight.numel() == 0 and emb.weight_scale_inv.numel() == 0, (
        "a row source still allocated a table to serve rows it does not own"
    )
    ids = torch.zeros((4, emb.part_n_hash_cols), dtype=torch.int64, device="cuda")
    out = torch.zeros((4, emb.part_n_hash_cols, SEAM_DIM), dtype=torch.bfloat16,
                      device="cuda")
    emb.lookup(ids, out)
    assert emb.nvme_table.looked and emb.nvme_table.looked[0][0] is ids, (
        "lookup did not reach the row source"
    )


@requires_cuda
def test_a_row_source_refuses_the_arms_that_materialize(seam):
    for name, kwargs in (
        ("cpu_offload", {"cpu_offload": True}),
        ("dp_shared_memory", {"cpu_offload": True, "dp_shared_memory": True}),
        ("packed_fp4", {"packed_fp4": True}),
    ):
        try:
            _build(row_source=lambda *_: _Recorder(), **kwargs)
        except ValueError:
            continue
        pytest.fail(
            f"a row source accepted the {name} arm, which serves rows out of a "
            "table it never allocated"
        )


@requires_cuda
def test_the_shard_start_moves_ownership_not_addresses(checkpoint):
    root, payload, scales = checkpoint
    overlap = torch.arange(16, 32, dtype=torch.int64, device="cuda")
    whole = torch.empty((16, DIM), dtype=torch.bfloat16, device="cuda")
    _store(root).lookup(overlap, whole)
    same = torch.empty_like(whole)
    _store(root, row_start=16, shard_rows=ROWS - 16).lookup(overlap, same)
    torch.cuda.synchronize()
    assert torch.equal(whole, same), (
        "a global id addressed a different row once the shard moved: the id is "
        "being rebased twice, or not at all"
    )
    below = torch.arange(16, dtype=torch.int64, device="cuda")
    unowned = torch.zeros((16, DIM), dtype=torch.bfloat16, device="cuda") + 1.0
    _store(root, row_start=16, shard_rows=ROWS - 16).lookup(below, unowned)
    torch.cuda.synchronize()
    assert torch.count_nonzero(unowned) == 0, (
        "a row below the shard start was served by that shard"
    )
