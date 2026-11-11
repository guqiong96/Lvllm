# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram table placement on the NVIDIA path (offline, tiny synthetic table).

EngramConfig.cpu_offload defaults to True -- the host-table placement that
sglang selects with SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE -- but the NVIDIA
subclass builds the table in its own _allocate_weights and used to hand the
base constructor only the shape arguments. The base assigns
self.cpu_offload / dp_shared_memory / use_thp itself, so that call reset the
placement to "device" and a 2x5060 Ti boot died allocating ~46 GiB per rank
while the "offloaded to pinned host memory" line still printed (it read the
argument, not the overwritten attribute).

The cpu_offload=False case is the control: it proves the constructor really
does put the table in HBM when asked, which is exactly what the offload case
used to do by accident. Shapes are deliberately tiny so both tables cost a few
KiB.
"""

import pytest
import torch

from vllm.models.deepseek_v41.common import engram as common
from vllm.models.deepseek_v41.nvidia import engram as nvidia

NUM_EMBEDDINGS = 256
HEAD_SIZES = (64, 64, 64, 64)
DIM = 128

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="placement of the device-resident table needs a CUDA device",
)


@pytest.fixture(autouse=True)
def _fake_tp2(monkeypatch):
    """Stand in for the parallel state: TP2, DP1, UVA available."""
    monkeypatch.setattr(nvidia, "get_engram_dp_size", lambda: 1)
    monkeypatch.setattr(nvidia, "is_uva_available", lambda: True)
    monkeypatch.setattr(common, "get_engram_dp_size", lambda: 1)
    monkeypatch.setattr(common, "is_uva_available", lambda: True)
    monkeypatch.setattr(common, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(common, "get_tensor_model_parallel_rank", lambda: 0)


def build(**kwargs):
    # Production builds the model inside a CUDA device context, which is what
    # makes the host-table path's explicit device="cpu" matter; without it both
    # cases would land on the CPU by default and the control would prove nothing.
    with torch.device("cuda"):
        return nvidia.ParallelEngramEmbedding(
            NUM_EMBEDDINGS, DIM, HEAD_SIZES, block_size=32, **kwargs
        )


def test_host_offload_reaches_the_allocation():
    emb = build(cpu_offload=True, dp_shared_memory=False)
    # The attribute is what _allocate_weights branches on.
    assert emb.cpu_offload is True
    assert emb.weight.device.type == "cpu", (
        "cpu_offload=True still allocated the Engram table on the GPU: the "
        "placement flag is being dropped between the subclass and the base"
    )
    assert emb.weight_scale_inv.device.type == "cpu"


def test_device_resident_is_still_possible():
    # Control for the test above: without the flag the table is a CUDA tensor,
    # so the device assertion above cannot pass by never touching the GPU.
    emb = build(cpu_offload=False, dp_shared_memory=False)
    assert emb.cpu_offload is False
    assert emb.weight.device.type == "cuda"
    assert emb.weight_scale_inv.device.type == "cuda"


def test_both_placements_agree_on_geometry():
    # Placement must not change the shard layout, otherwise the control above
    # would be comparing two different tables.
    host = build(cpu_offload=True)
    device = build(cpu_offload=False)
    assert (host.part_num_embeddings, host.dim, host.part_n_hash_cols) == (
        device.part_num_embeddings,
        device.dim,
        device.part_n_hash_cols,
    )
    assert host.weight.shape == device.weight.shape
