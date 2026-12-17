# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 vLLM contributors
"""Band the mHC post boundary and write its residual in place (CUDA).

The prefill mHC boundary consumes the previous residual stream; writing the
post result back into it removes the full-width residual copy (480 MiB at a
12288-row super-chunk on DSV4.1). The super-chunk plan cuts the boundary into
inner bands so its other transients stay band-sized too.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.kernels.mhc.tilelang import (
    mhc_fused_post_pre_delayed_tilelang,
    mhc_fused_post_pre_delayed_tilelang_reuse_residual,
    mhc_post_tilelang,
    mhc_post_tilelang_reuse_residual,
)
from vllm.model_executor.kernels.mhc.tilelang_kernels import (
    mhc_fused_post_pre_split_config,
)
from vllm.model_executor.layers.mhc import HAS_TILELANG_MHC
from vllm.models.deepseek_v41.nvidia.ops import mhc as mhc_ops
from vllm.v1.worker.gpu.super_chunk_plan import SuperChunkPlan, compute_token_bounds
from vllm.utils.torch_utils import set_random_seed

pytestmark = pytest.mark.skipif(
    not HAS_TILELANG_MHC, reason="TileLang MHC support required"
)

DEVICE = "cuda"


def _delayed_inputs(num_tokens: int, hidden_size: int = 4096, hc_mult: int = 4):
    mix_size = hc_mult * (hc_mult + 2)
    x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=DEVICE)
    residual = torch.randn(
        num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device=DEVICE
    )
    post_layer_mix = torch.rand(num_tokens, hc_mult, 1, device=DEVICE)
    comb_res_mix = torch.rand(num_tokens, hc_mult, hc_mult, device=DEVICE)
    fn = torch.randn(mix_size, hc_mult * hidden_size, device=DEVICE) * 0.02
    scale = torch.tensor([0.5, 0.25, 1.0], device=DEVICE)
    base = torch.randn(mix_size, device=DEVICE)
    weight = torch.empty(hidden_size, dtype=torch.bfloat16, device=DEVICE)
    weight.uniform_(0.5, 1.5)
    pre_mix = torch.rand(num_tokens, hc_mult, device=DEVICE)
    return (
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        scale,
        base,
        weight,
        pre_mix,
    )


@pytest.mark.parametrize("num_tokens", [8, 33, 257])
def test_delayed_post_pre_reuse_residual_is_exact(num_tokens):
    set_random_seed(0)
    x, residual, post, comb, fn, scale, base, weight, pre_mix = _delayed_inputs(
        num_tokens
    )
    args = (fn, scale, base, 1e-20, 1e-6, 1e-6, 2.0, 20)

    expected = mhc_fused_post_pre_delayed_tilelang(
        x,
        residual,
        post,
        comb,
        *args,
        pre_mix=pre_mix,
        norm_weight=weight,
        norm_eps=1e-6,
        capture_aux=True,
    )
    untouched = residual.clone()
    assert torch.equal(residual, untouched)

    actual = mhc_fused_post_pre_delayed_tilelang_reuse_residual(
        x,
        residual,
        post,
        comb,
        *args,
        pre_mix=pre_mix,
        norm_weight=weight,
        norm_eps=1e-6,
        capture_aux=True,
    )
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got, want)
    unfused = mhc_fused_post_pre_split_config(num_tokens, 4096, 4) is None
    assert (actual[0].data_ptr() == residual.data_ptr()) == unfused
    # Control: the custom op stays out-of-place, so its residual is a new buffer.
    assert expected[0].data_ptr() != residual.data_ptr()


@pytest.mark.parametrize("num_tokens", [1, 17, 100])
def test_post_reuse_residual_is_exact(num_tokens):
    set_random_seed(0)
    x, residual, post, comb, *_ = _delayed_inputs(num_tokens)
    expected = mhc_post_tilelang(x, residual, post, comb)
    untouched = residual.clone()
    assert torch.equal(residual, untouched)

    actual = mhc_post_tilelang_reuse_residual(x, residual, post, comb)
    assert actual.data_ptr() == residual.data_ptr()
    assert torch.equal(actual, expected)
    # Control: the out-of-place op must not have overwritten its input.
    assert not torch.equal(residual, untouched)


def _active_plan(num_tokens: int, inner: int) -> SimpleNamespace:
    return SimpleNamespace(
        super_chunk_plan=SuperChunkPlan(
            inner=inner,
            num_tokens=num_tokens,
            bounds=compute_token_bounds(num_tokens, inner),
        )
    )


@pytest.fixture
def plan_ctx(monkeypatch):
    def install(ctx):
        monkeypatch.setattr(mhc_ops, "is_forward_context_available", lambda: True)
        monkeypatch.setattr(mhc_ops, "get_forward_context", lambda: ctx)

    install(SimpleNamespace(super_chunk_plan=None))
    return install


def test_banded_shifted_post_pre_matches_monolith(plan_ctx, monkeypatch):
    set_random_seed(0)
    num_tokens, inner = 100, 40
    x, residual, post, comb, fn, scale, base, weight, pre_mix = _delayed_inputs(
        num_tokens
    )
    monkeypatch.setattr(mhc_ops, "_ampere_mhc", lambda *a: False)
    monkeypatch.setattr(mhc_ops, "_split_projection", lambda *a: False)
    monkeypatch.setattr(mhc_ops, "can_use_mega_mhc", lambda *a: False)
    ref = mhc_ops.mhc_shifted_post_pre(
        x,
        residual,
        post,
        comb,
        fn,
        scale,
        base,
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_mix=pre_mix,
        norm_weight=weight,
        capture_aux=True,
    )
    original_residual = residual.clone()
    assert torch.equal(residual, original_residual)
    assert ref[0].data_ptr() != residual.data_ptr()

    shapes = []
    real = mhc_ops.mhc_fused_post_pre_delayed_tilelang_reuse_residual

    def spy(*args, **kwargs):
        shapes.append(args[1].shape[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(
        mhc_ops, "mhc_fused_post_pre_delayed_tilelang_reuse_residual", spy
    )
    plan_ctx(_active_plan(num_tokens, inner))
    out = mhc_ops.mhc_shifted_post_pre(
        x,
        residual,
        post,
        comb,
        fn,
        scale,
        base,
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_mix=pre_mix,
        norm_weight=weight,
        capture_aux=True,
    )
    assert shapes == [40, 40, 20]
    assert out[0].data_ptr() == residual.data_ptr()
    assert not torch.equal(residual, original_residual)
    for got, want in zip(out, ref, strict=True):
        assert got.shape == want.shape
        torch.testing.assert_close(got, want, atol=5e-3, rtol=5e-3)


def test_banded_post_matches_monolith(plan_ctx, monkeypatch):
    set_random_seed(0)
    num_tokens, inner = 100, 40
    x, residual, post, comb, *_ = _delayed_inputs(num_tokens)
    expected = mhc_post_tilelang(x, residual, post, comb)
    original = residual.clone()

    shapes = []
    real = mhc_ops.mhc_post_tilelang_reuse_residual

    def spy(*args, **kwargs):
        shapes.append(args[1].shape[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(mhc_ops, "mhc_post_tilelang_reuse_residual", spy)
    plan_ctx(_active_plan(num_tokens, inner))
    actual = mhc_ops.mhc_post_banded(x, residual, post, comb)
    assert shapes == [40, 40, 20]
    assert actual.data_ptr() == residual.data_ptr()
    assert torch.equal(actual, expected)
    assert not torch.equal(residual, original)


def test_plan_that_does_not_cover_the_rows_is_not_used(plan_ctx):
    plan_ctx(
        SimpleNamespace(
            super_chunk_plan=SuperChunkPlan(
                inner=4,
                num_tokens=9,
                bounds=((0, 4), (4, 8)),
            )
        )
    )
    assert mhc_ops._super_chunk_bands(9) is None
    plan_ctx(
        SimpleNamespace(
            super_chunk_plan=SuperChunkPlan(
                inner=4,
                num_tokens=9,
                bounds=((0, 4), (4, 8), (8, 9)),
            )
        )
    )
    assert mhc_ops._super_chunk_bands(9) == [(0, 4), (4, 8), (8, 9)]


def test_write_kv_boundary_preserves_residual(plan_ctx, monkeypatch):
    set_random_seed(0)
    num_tokens, inner = 100, 40
    x, residual, post, comb, fn, scale, base, weight, pre_mix = _delayed_inputs(
        num_tokens
    )
    monkeypatch.setattr(mhc_ops, "_ampere_mhc", lambda *a: False)
    monkeypatch.setattr(mhc_ops, "_split_projection", lambda *a: False)
    monkeypatch.setattr(mhc_ops, "can_use_mega_mhc", lambda *a: False)
    plan_ctx(_active_plan(num_tokens, inner))
    original = residual.clone()
    out = mhc_ops.mhc_shifted_post_pre(
        x,
        residual,
        post,
        comb,
        fn,
        scale,
        base,
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_mix=pre_mix,
        norm_weight=weight,
        capture_aux=False,
        preserve_residual=True,
    )
    assert torch.equal(residual, original)
    assert out[0].data_ptr() != residual.data_ptr()
