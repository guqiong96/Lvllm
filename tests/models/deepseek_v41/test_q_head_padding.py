# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Q head padding for the MLA row paths (CPU only).

`forward_mqa` asserts `output.shape == q.shape`, and the output buffer is sized
by `padded_heads` (the FP8 MLA kernel wants 64 or 128 heads). Only the
fp8_ds_mla fused insert pads q itself; the plain bf16 and per-tensor fp8 paths
returned the row at `n_local_heads` and left the padding to nobody, so a TP2
deployment (32 local heads, padded 64) failed its first request with
"output buffer shape [1024, 64, 512] must match q shape [1024, 32, 512]"
(DeepSeek-V4-Flash 0731 on 2x3090, 2026-11-12).
"""

from types import SimpleNamespace

import torch

from vllm.models.deepseek_v4.attention import DeepseekV4Attention

TOKENS, HEADS, DIM = 8, 32, 512
PADDED = 64


def _layer(n_local: int, padded: int):
    stub = SimpleNamespace(n_local_heads=n_local, padded_heads=padded)
    return stub, DeepseekV4Attention._pad_q_heads


def test_tp2_row_padded_to_the_padded_head_count():
    stub, pad = _layer(HEADS, PADDED)
    q = torch.arange(TOKENS * HEADS * DIM, dtype=torch.float32).reshape(TOKENS, HEADS, DIM)
    out = pad(stub, q)
    assert out.shape == (TOKENS, PADDED, DIM)
    # The real heads keep their values; the padding slots are zero.
    assert torch.equal(out[:, :HEADS], q)
    assert torch.count_nonzero(out[:, HEADS:]) == 0


def test_an_already_padded_q_is_returned_untouched():
    stub, pad = _layer(PADDED, PADDED)
    q = torch.zeros(TOKENS, PADDED, DIM)
    assert pad(stub, q) is q


def test_fp8_q_keeps_its_dtype():
    stub, pad = _layer(HEADS, PADDED)
    q = torch.zeros(TOKENS, HEADS, DIM, dtype=torch.float8_e4m3fn)
    out = pad(stub, q)
    assert out.shape == (TOKENS, PADDED, DIM)
    assert out.dtype == torch.float8_e4m3fn


def test_the_padding_is_not_a_no_op():
    """Control: without the padding the shapes disagree, which is exactly the
    assertion the field hit -- a helper that returned its input would pass the
    two tests above for the already-padded case and prove nothing."""
    stub, pad = _layer(HEADS, PADDED)
    q = torch.zeros(TOKENS, HEADS, DIM)
    assert q.shape != (TOKENS, PADDED, DIM)
    assert pad(stub, q).shape == (TOKENS, PADDED, DIM)
