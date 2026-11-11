# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Slicing a super-chunk step's model inputs and metadata per plan slice.

The design says every component but the lk_moe MoE walks a wide forward in
``inner``-sized slices; the runner used to hand the model one SUB_M-wide batch
and rely on each layer to loop, which still left every token-axis buffer at
SUB_M width (measured 2026-11-11 on qwen38 2x5060Ti: a ~3 GiB profile peak for
32768 tokens against the reference's ~0.9 GiB).

The two helpers here cut the inputs and the per-layer metadata for slice
``i``. They must be conservative: only a tensor whose leading axis is the batch
may be cut, since block tables, weights and scalars ride along untouched.
"""

import torch

from vllm.v1.worker.gpu.model_runner import (
    _sc_slice_attn_metadata,
    _sc_slice_model_inputs,
)

TOTAL = 10


def test_token_axis_tensors_are_cut_and_everything_else_is_not():
    inputs = {
        "input_ids": torch.arange(TOTAL),
        "positions": torch.arange(TOTAL).unsqueeze(0).repeat(2, 1),  # 2 x TOTAL
        "inputs_embeds": None,
        "block_table": torch.zeros(2, 4, dtype=torch.int32),  # not token-axis
    }
    out = _sc_slice_model_inputs(inputs, 4, 7, TOTAL)
    assert out["input_ids"].tolist() == [4, 5, 6], out["input_ids"]
    # A 2-D tensor whose leading axis is not the batch stays whole: positions
    # here is [start, end), so the batch is axis 1 and must not be cut.
    assert out["positions"].shape == (2, TOTAL), out["positions"].shape
    assert out["inputs_embeds"] is None
    assert out["block_table"].shape == (2, 4)


def test_metadata_lists_are_indexed_and_singles_pass_through():
    meta = {
        "layer.a": ["slice0", "slice1"],
        "layer.b": "plain",
    }
    assert _sc_slice_attn_metadata(meta, 1) == {"layer.a": "slice1", "layer.b": "plain"}


def test_non_dict_metadata_is_returned_unchanged():
    # Control: a plain step's metadata is one object, not a per-slice map.
    obj = object()
    assert _sc_slice_attn_metadata(obj, 0) is obj
