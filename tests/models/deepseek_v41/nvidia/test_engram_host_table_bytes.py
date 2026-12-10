# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How much host memory the Engram table costs, and who decides.

`use_thp` reaches the NVIDIA CPU-offload table only through one method: the two
sites that used to call `torch.empty(pin_memory=True)` themselves -- the load-time
allocation and the deferred fill after the checkpoint sweep -- both go through
`_allocate_host_table` now. That matters because the pinned allocator rounds a
request up to a power of two: measured 2026-12-10 on this model, one rank's layer
table asks for 45.78 GiB of weights plus 1.43 GiB of scales and the process
resident grows by 66.00 GiB, so a node holds ~75 GiB more host memory than the
tables contain and faults every base page of it while loading. The huge-page path
takes the exact bytes, which is also what `collapse_huge_pages()` and the
checkpoint-cache drops along the `use_thp` branch were written for.
"""

import ast
import inspect
from pathlib import Path

import pytest
import torch

from vllm.models.deepseek_v41.nvidia import engram as nvidia_engram

ParallelEngramEmbedding = nvidia_engram.ParallelEngramEmbedding

ROWS = 4096
DIM = 256
BLOCK = 32
SCALE_DIM = DIM // BLOCK


class FakeEmbedding:
    """Only what `_allocate_host_table` and the deferred fill read."""

    _allocate_host_table = ParallelEngramEmbedding._allocate_host_table
    flush_deferred_host_fills = ParallelEngramEmbedding.flush_deferred_host_fills

    def __init__(self, use_thp: bool, defer: bool):
        self.part_num_embeddings = ROWS
        self.dim = DIM
        self.block_size = BLOCK
        self.use_thp = use_thp
        self.cpu_offload = True
        self._packed = None
        self._shared_memory = None
        self._host_table_deferred = defer
        self._pending_host_fills: list = []
        self._host_fill_loader = None
        self._views = None
        self._view_src = None
        self._weight_loader = None
        placeholder = torch.empty(ROWS, DIM, dtype=torch.float8_e4m3fn, device="cpu")
        self.weight = placeholder
        self.weight_scale_inv = torch.empty(
            ROWS, SCALE_DIM, dtype=torch.uint8, device="cpu"
        )

    @property
    def _uses_small_host_pages(self) -> bool:
        return self.cpu_offload and self._packed is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="registering needs CUDA")
def test_use_thp_holds_the_table_at_its_exact_size():
    self = FakeEmbedding(use_thp=True, defer=False)
    weight, scales = self._allocate_host_table()
    assert weight.shape == (ROWS, DIM) and weight.dtype == torch.float8_e4m3fn
    assert scales.shape == (ROWS, SCALE_DIM) and scales.dtype == torch.uint8
    assert self._packed is not None, "use_thp did not take the huge-page path"
    assert self._packed.numel() == ROWS * DIM + ROWS * SCALE_DIM, "not the exact bytes"
    assert weight.data_ptr() == self._packed.data_ptr()
    assert scales.data_ptr() == self._packed.data_ptr() + ROWS * DIM
    assert not self._uses_small_host_pages


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinning needs CUDA")
def test_without_use_thp_the_table_is_pinned_as_before():
    self = FakeEmbedding(use_thp=False, defer=False)
    weight, scales = self._allocate_host_table()
    assert self._packed is None
    assert weight.shape == (ROWS, DIM) and scales.shape == (ROWS, SCALE_DIM)
    assert weight.is_pinned() and scales.is_pinned()
    assert self._uses_small_host_pages


def test_the_deferred_fill_rebinds_both_halves_through_that_allocator(monkeypatch):
    """The fill that runs after the checkpoint sweep is the one this launch takes,
    so it has to make the same choice rather than pin on its own."""
    monkeypatch.setattr(nvidia_engram, "_drop_page_cache_once", lambda why: None)
    self = FakeEmbedding(use_thp=False, defer=True)
    installed = []

    def allocate(s):
        part = (
            torch.zeros(ROWS, DIM, dtype=torch.float8_e4m3fn, device="cpu"),
            torch.zeros(ROWS, SCALE_DIM, dtype=torch.uint8, device="cpu"),
        )
        installed.append(part)
        return part

    monkeypatch.setattr(FakeEmbedding, "_allocate_host_table", allocate)
    self.flush_deferred_host_fills()
    assert len(installed) == 1, "the deferred fill allocated a host table elsewhere"
    (weight, scales) = installed[0]
    assert self.weight.data_ptr() == weight.data_ptr()
    assert self.weight_scale_inv.data_ptr() == scales.data_ptr()
    assert self.weight.shape == (ROWS, DIM)
    assert self.weight_scale_inv.shape == (ROWS, SCALE_DIM)
    assert not self._host_table_deferred


def test_the_host_table_is_allocated_in_one_place():
    source = Path(inspect.getfile(nvidia_engram)).read_text()
    tree = ast.parse(source)
    (table_class,) = (
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ParallelEngramEmbedding"
    )
    pinners = {
        method.name
        for method in table_class.body
        if isinstance(method, ast.FunctionDef)
        for node in ast.walk(method)
        if isinstance(node, ast.keyword)
        and node.arg == "pin_memory"
        and isinstance(node.value, ast.Constant)
        and node.value.value is True
    }
    assert pinners == {"_allocate_host_table"}, f"{pinners} pinned a table on their own"
    assert source.count("def _allocate_host_table") == 1
