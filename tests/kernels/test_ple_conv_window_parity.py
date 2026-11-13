# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A windowed PLE short conv must equal one dense pass, column for column.

The PLE short conv is depthwise with a receptive field of ``(K-1)*dilation``
tokens. SGLang's reference splits it over a super-chunk by convolving one
token-axis block at a time, prefixed by a gather of the ``state_len`` tokens
right before the window ("the depthwise receptive field is exactly that window,
so outputs and the final state match the single dense conv column for column").
That is what makes the block size a pure memory knob, instead of asking the
kernel to resume a mutable state slot mid-step -- which is where the align-mode
slot drift and the per-slice NaN came from on qwen38_tp2_3090.

This pins the property with the real op: one dense call versus blocks convolved
with a gathered prefix, plus a control whose window is too short and must NOT
match.
"""

from __future__ import annotations

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("needs a CUDA device", allow_module_level=True)

from vllm.models.qwen4_exp.common.ops.ple import ple_conv  # noqa: E402

C = 64
K = 4
DILATION = 3
STATE_LEN = (K - 1) * DILATION  # 9
T = 64
BLOCK = 16


def _inputs(seed: int = 0):
    torch.manual_seed(seed)
    x = torch.randn(T, C, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(C, K, dtype=torch.bfloat16, device="cuda")
    return x, w


def _dense(x, w):
    residual = torch.zeros_like(x)
    # Slot 0 is NULL_BLOCK_ID = 0: the kernel treats it as "inactive" and
    # writes nothing, so the whole comparison would be 0 == 0.
    state = torch.zeros(2, C, STATE_LEN, dtype=torch.bfloat16, device="cuda")
    offset = torch.ones(1, dtype=torch.int32, device="cuda")
    ple_conv(
        inputs=x,
        residual=residual,
        conv_state=state,
        conv_weights=w,
        state_indices=offset,
        outer_residual=None,
        mode="prefill",
        dilation=DILATION,
        query_start_loc=torch.tensor([0, T], dtype=torch.int32, device="cuda"),
        has_initial_states=torch.tensor([False], device="cuda"),
    )
    return residual


def _windowed(x, w, prefix: int):
    """Convolve each block inside a window prefixed by `prefix` earlier rows."""
    out = torch.zeros_like(x)
    for lo in range(0, T, BLOCK):
        hi = min(lo + BLOCK, T)
        start = max(0, lo - prefix)
        win = x[start:hi]
        buf = torch.zeros_like(win)
        state = torch.zeros(2, C, STATE_LEN, dtype=torch.bfloat16, device="cuda")
        offset = torch.ones(1, dtype=torch.int32, device="cuda")
        ple_conv(
            inputs=win,
            residual=buf,
            conv_state=state,
            conv_weights=w,
            state_indices=offset,
            outer_residual=None,
            mode="prefill",
            dilation=DILATION,
            query_start_loc=torch.tensor(
                [0, win.shape[0]], dtype=torch.int32, device="cuda"
            ),
            has_initial_states=torch.tensor([False], device="cuda"),
        )
        out[lo:hi] = buf[lo - start :]
    return out


def test_windowed_conv_matches_one_dense_pass():
    x, w = _inputs()
    dense = _dense(x, w)
    windowed = _windowed(x, w, prefix=STATE_LEN)
    bad = int((windowed != dense).sum())
    assert bad == 0, f"{bad}/{dense.numel()} columns differ from the dense pass"


def test_the_control_window_is_too_short():
    """Must-fail control: a window shorter than the receptive field cannot work.

    Without this, a windowed path that simply ignored the prefix would also
    "pass" on the first block and hide the bug on every later one.
    """
    x, w = _inputs()
    dense = _dense(x, w)
    short = _windowed(x, w, prefix=STATE_LEN - 4)
    assert int((short != dense).sum()) > 0, (
        "a too-short window still matched; the comparison proves nothing"
    )
