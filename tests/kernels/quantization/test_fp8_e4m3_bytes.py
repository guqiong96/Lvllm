# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The hand-written e4m3 byte decoder vs a native fp8 cast.

Kernels on GPUs that cannot name fp8e4nv read every fp8 KV row through
e4m3fn_u8_to_f32, so its 256 codes are the whole contract. The reference is
torch's own cast, made on the CPU, so this says what the codes mean whatever
GPU the test runs on.
"""

import torch

from vllm.model_executor.layers.quantization.utils.fp8_emulate import (
    e4m3fn_u8_to_f32,
    f32_to_e4m3fn_u8,
)
from vllm.triton_utils import tl, triton

ALL_BYTES = torch.arange(256, dtype=torch.uint8)

#: torch's own meaning of every e4m3fn byte, as f32 (0x7F/0xFF are NaN).
NATIVE_F32 = ALL_BYTES.view(torch.float8_e4m3fn).float()

#: The codes whose only requirement is that they stay NaN.
NAN_CODES = torch.isnan(NATIVE_F32)
FINITE_CODES = ~NAN_CODES


@triton.jit
def _decode_bytes(src, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(dst + offs, e4m3fn_u8_to_f32(tl.load(src + offs, mask=mask)), mask=mask)


@triton.jit
def _round_trip_bytes(src, codes, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    code = f32_to_e4m3fn_u8(tl.load(src + offs, mask=mask))
    tl.store(codes + offs, code, mask=mask)
    tl.store(dst + offs, e4m3fn_u8_to_f32(code), mask=mask)


def _decode(values: torch.Tensor) -> torch.Tensor:
    """The decoder's answer for a table of bytes, on the CPU for comparing."""
    src = values.to("cuda")
    out = torch.empty(src.numel(), dtype=torch.float32, device="cuda")
    _decode_bytes[(1,)](src, out, src.numel(), BLOCK=256)
    return out.cpu()


def _round_trip(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """f32 -> e4m3 byte -> f32, both halves of the trip."""
    src = values.to("cuda")
    codes = torch.empty(src.numel(), dtype=torch.uint8, device="cuda")
    out = torch.empty(src.numel(), dtype=torch.float32, device="cuda")
    _round_trip_bytes[(1,)](src, codes, out, src.numel(), BLOCK=8)
    return codes.cpu(), out.cpu()


def _matches_native(decoded: torch.Tensor) -> bool:
    """Bitwise on the finite codes, NaN-ness on the two NaN codes."""
    return bool(
        torch.equal(decoded[FINITE_CODES], NATIVE_F32[FINITE_CODES])
        and bool(torch.isnan(decoded[NAN_CODES]).all())
    )


def test_every_e4m3_byte_decodes_to_the_native_cast():
    assert _matches_native(_decode(ALL_BYTES))


def test_a_shifted_byte_table_does_not_pass_the_gate_above():
    # The comparison is by byte index, so a table shifted by one code cannot
    # satisfy it: this is what makes the gate above mean something.
    shifted = ((ALL_BYTES.to(torch.int32) + 1) % 256).to(torch.uint8)
    assert not _matches_native(_decode(shifted))


def test_a_nan_value_survives_the_fp8_round_trip_as_nan():
    codes, out = _round_trip(torch.tensor([float("nan"), -float("nan")]))
    assert codes.tolist() == [0x7F, 0xFF]
    assert bool(torch.isnan(out).all())


def test_the_largest_finite_code_survives_the_round_trip_finite():
    # Without this, the test above would pass on a decoder that returned NaN
    # for everything.
    codes, out = _round_trip(torch.tensor([448.0, -448.0]))
    assert codes.tolist() == [0x7E, 0xFE]
    assert out.tolist() == [448.0, -448.0]
