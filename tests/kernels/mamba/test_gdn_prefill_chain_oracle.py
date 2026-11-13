# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A prefill chain must equal a single wide call -- judged, not assumed.

A super-chunk step runs a prefill as several slice-sized GDN calls, threading
the recurrent state through the pool. Before trusting any tolerance between
"one wide call" and "N chained calls" there has to be an independent reference,
because neither arrangement is privileged: the kernel could be wrong in both.

This builds the reference from the definition -- the gated delta rule applied
token by token in float64:

    H_t = exp(g_t) * H_{t-1} + beta_t * k_t (x) (v_t - exp(g_t) k_t^T H_{t-1})
    o_t = scale * q_t^T H_t

and answers three questions, each with a control that must fail:

1. does the oracle describe the kernel at all? (single-chunk sizes, where
   slicing cannot matter -- if the oracle disagreed there, it explains nothing)
2. does the oracle reject a wrong recurrence? (drop the decay: must disagree)
3. is a chained call bit-identical to one wide call? (the actual question)

Run: python -m pytest tests/kernels/mamba/test_gdn_prefill_chain_oracle.py
"""

from __future__ import annotations

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("needs a CUDA device", allow_module_level=True)

from vllm.third_party.flash_linear_attention.ops import (  # noqa: E402
    chunk_gated_delta_rule as fla,
)
from vllm.third_party.flash_linear_attention.ops.index import (  # noqa: E402
    prepare_chunk_indices,
    prepare_chunk_offsets,
)

H = HG = 2
K, V = 64, 32
FLA_CHUNK = 64
SCALE = K**-0.5


def _inputs(T: int, seed: int = 0):
    torch.manual_seed(seed)
    q = torch.nn.functional.normalize(
        torch.randn(1, T, HG, K, dtype=torch.float32, device="cuda"), dim=-1
    ).to(torch.bfloat16)
    k = torch.nn.functional.normalize(
        torch.randn(1, T, HG, K, dtype=torch.float32, device="cuda"), dim=-1
    ).to(torch.bfloat16)
    v = torch.randn(1, T, H, V, dtype=torch.bfloat16, device="cuda") * 0.5
    beta = (torch.rand(1, T, H, dtype=torch.float32, device="cuda") * 0.9 + 0.05)
    # ~0.9995/token: long enough that a slice boundary is not washed out.
    g = torch.full((1, T, H), -5e-4, dtype=torch.float32, device="cuda")
    g = g + torch.randn(1, T, H, dtype=torch.float32, device="cuda") * 1e-4
    return q, k, v, beta.to(torch.bfloat16), g


def _oracle(q, k, v, beta, g, s0=None, drop_decay=False):
    """The recurrence in float64. Returns (out [T,H,V], state [H,V,K])."""
    T = q.shape[1]
    qd, kd, vd = q.double(), k.double(), v.double()
    bd, gd = beta.double(), g.double()
    # The kernel keeps the state as (V, K) per head; H is its transpose.
    S = (
        torch.zeros(H, V, K, dtype=torch.float64, device="cuda")
        if s0 is None
        else s0.double()
    )
    out = torch.zeros(T, H, V, dtype=torch.float64, device="cuda")
    for t in range(T):
        decay = (
            torch.ones(H, dtype=torch.float64, device="cuda")
            if drop_decay
            else gd[0, t].exp()
        )
        S = S * decay[:, None, None]
        for h in range(H):
            pred = S[h] @ kd[0, t, h]          # [V]
            S[h] += bd[0, t, h] * torch.outer(vd[0, t, h] - pred, kd[0, t, h])
        for h in range(H):
            out[t, h] = SCALE * (S[h] @ qd[0, t, h])
    return out, S


def _kernel(q, k, v, beta, g, s0=None):
    T = q.shape[1]
    cu = torch.tensor([0, T], dtype=torch.int32, device="cuda")
    ci = prepare_chunk_indices(cu.cpu(), FLA_CHUNK).to("cuda")
    co = prepare_chunk_offsets(cu.cpu(), FLA_CHUNK).to("cuda")
    st = (
        torch.zeros(1, H, V, K, dtype=torch.float32, device="cuda")
        if s0 is None
        else s0.float().unsqueeze(0).contiguous()
    )
    o, fs = fla(
        q=q, k=k, v=v, g=g, beta=beta, initial_state=st,
        output_final_state=True, cu_seqlens=cu, chunk_indices=ci,
        chunk_offsets=co, use_qk_l2norm_in_kernel=False,
    )
    return o.squeeze(0).float(), fs.squeeze(0).float()


def _reldiff(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def test_oracle_describes_the_kernel():
    """Single-chunk sizes: slicing is a no-op there, so the oracle must match.

    Without this the rest of the file would compare everything against a
    reference that may simply be wrong.
    """
    for T in (FLA_CHUNK, 2 * FLA_CHUNK):
        q, k, v, beta, g = _inputs(T)
        ref, ref_s = _oracle(q, k, v, beta, g)
        out, state = _kernel(q, k, v, beta, g)
        assert _reldiff(out, ref) < 0.02, f"T={T}: oracle vs kernel out"
        assert _reldiff(state, ref_s) < 0.02, f"T={T}: oracle vs kernel state"


def test_oracle_control_rejects_a_wrong_recurrence():
    """The must-fail control: without the decay it cannot pass the check above."""
    T = 2 * FLA_CHUNK
    q, k, v, beta, g = _inputs(T)
    wrong, _ = _oracle(q, k, v, beta, g, drop_decay=True)
    out, _ = _kernel(q, k, v, beta, g)
    assert _reldiff(out, wrong) > 0.01, (
        "dropping the decay did not change the result; the comparison above "
        "would then hold for any recurrence at all"
    )


def test_chained_prefill_is_bit_identical_to_one_wide_call():
    """The question: two 512-token calls (second resumes) vs one 1024-token call.

    Both are checked against the oracle as well, so "they agree" cannot be two
    copies of the same mistake.
    """
    T, half = 1024, 512
    q, k, v, beta, g = _inputs(T)
    ref, ref_s = _oracle(q, k, v, beta, g)

    out_wide, state_wide = _kernel(q, k, v, beta, g)
    out_a, state_a = _kernel(q[:, :half], k[:, :half], v[:, :half],
                             beta[:, :half], g[:, :half])
    out_b, state_b = _kernel(q[:, half:], k[:, half:], v[:, half:],
                             beta[:, half:], g[:, half:], s0=state_a)
    # Element-wise identity, counted rather than compared with torch.equal:
    # the values are identical but the two tensors come from different (view)
    # storages, and torch.equal answers on more than the numbers here.
    for name, a, b in (
        ("first slice", out_a, out_wide[:half]),
        ("resumed slice", out_b, out_wide[half:]),
        ("final state", state_b, state_wide),
    ):
        bad = int((a != b).sum())
        assert bad == 0, f"{name}: {bad}/{a.numel()} elements differ"

    # ... and both arrangements answer to the independent reference.
    assert _reldiff(out_wide, ref) < 0.02
    out_chain = torch.cat([out_a, out_b], dim=0)
    assert _reldiff(out_chain, ref) < 0.02
    assert _reldiff(state_b, ref_s) < 0.02
