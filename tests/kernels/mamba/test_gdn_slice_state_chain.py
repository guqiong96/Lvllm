# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Splitting a recurrent prefill must not change its result (GPU, seconds).

A super-chunk step runs a long prompt as several slice-sized calls, and a
recurrent layer only stays correct if the state one slice leaves behind is the
state the next slice resumes from. Qwen3.8 on 2x3090 shows what happens when it
is not: prompt-logprobs turn NaN from the start of the second slice onward
(bug ledger 2026-11-12, "hidden from row 1024 on").

This compares the two arrangements on the real ``_forward_core``:

  * one call over 2048 tokens, and
  * two calls over 1024 tokens each, the second one resuming the state the first
    wrote,

and additionally repeats the whole comparison with a *cold* second call (the
state deliberately not threaded), which must NOT match. Without that control a
launch that ignored the state entirely would also "pass".

Run: python -m pytest tests/kernels/mamba/test_gdn_slice_state_chain.py
"""

from __future__ import annotations

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("needs a CUDA device", allow_module_level=True)

# The helpers live in test_gdn_forward_core_split.py, but that module skips
# itself on anything below SM10x, and the path under test here is SM86's
# Triton/FLA one. So they are inlined instead of imported.
import types  # noqa: E402
from unittest.mock import patch  # noqa: E402

from tests.v1.attention.utils import create_vllm_config  # noqa: E402
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn  # noqa: E402
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (  # noqa: E402
    ChunkGatedDeltaRule,
    QwenGatedDeltaNetAttention,
)

H, HV, K, V = 4, 8, 128, 128
CONV_KERNEL = 4
KEY_DIM, VALUE_DIM = H * K, HV * V
CONV_DIM = 2 * KEY_DIM + VALUE_DIM
BLOCK_SIZE = 16
PREFIX = "model.layers.0.linear_attn"


def _make_vllm_config():
    return create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B",
        block_size=BLOCK_SIZE,
        hf_config_override={"linear_key_head_dim": K},
    )


def _build_layer(
    vllm_config, conv_state, ssm_state, A_log, dt_bias, conv_weight, conv_bias
):
    """A minimal object that runs the real ``_forward_core`` bound to it."""
    layer = types.SimpleNamespace()
    layer.prefix = PREFIX
    layer.enable_packed_recurrent_decode = False
    layer.tp_size = 1
    layer.num_k_heads = H
    layer.num_v_heads = HV
    layer.head_k_dim = K
    layer.head_v_dim = V
    layer.key_dim = KEY_DIM
    layer.value_dim = VALUE_DIM
    layer.activation = "silu"
    layer.A_log = A_log
    layer.dt_bias = dt_bias
    layer.conv1d = types.SimpleNamespace(weight=conv_weight, bias=conv_bias)
    layer.kv_cache = (conv_state, ssm_state)
    with set_current_vllm_config(vllm_config):
        layer.chunk_gated_delta_rule = ChunkGatedDeltaRule()
    layer.gdn_prefill_backend = layer.chunk_gated_delta_rule.gdn_prefill_backend
    for name in ("rearrange_mixed_qkv", "_forward_core"):
        setattr(
            layer, name, types.MethodType(getattr(QwenGatedDeltaNetAttention, name), layer)
        )
    return layer


def _run_forward_core(layer, meta, mixed_qkv, b, a, num_tokens):
    core_attn_out = torch.zeros(
        num_tokens, HV, V, dtype=mixed_qkv.dtype, device=mixed_qkv.device
    )
    ctx = types.SimpleNamespace(attn_metadata={PREFIX: meta})
    with patch.object(qwen_gdn_linear_attn, "get_forward_context", return_value=ctx):
        layer._forward_core(
            mixed_qkv=mixed_qkv.clone(), b=b.clone(), a=a.clone(),
            core_attn_out=core_attn_out,
        )
    return core_attn_out
from tests.v1.attention.utils import (  # noqa: E402
    BatchSpec,
    create_common_attn_metadata,
)
from vllm.config import set_current_vllm_config  # noqa: E402
from vllm.model_executor.layers.mamba.mamba_utils import (  # noqa: E402
    MambaStateShapeCalculator,
)
from vllm.v1.attention.backends.gdn_attn import (  # noqa: E402
    GDNAttentionMetadataBuilder,
)
from vllm.v1.kv_cache_interface import MambaSpec  # noqa: E402

SLICE = 1024
TWO = 2 * SLICE


def _builder(vllm_config, device):
    return GDNAttentionMetadataBuilder(
        # The builder annotates this as AttentionSpec but asserts MambaSpec.
        kv_cache_spec=MambaSpec(
            block_size=BLOCK_SIZE, shapes=((16, 64),), dtypes=(torch.float16,)
        ),
        layer_names=[PREFIX],
        vllm_config=vllm_config,
        device=device,
    )


def _meta(builder, seq_len, query_len, device):
    batch = BatchSpec(seq_lens=[seq_len], query_lens=[query_len])
    common = create_common_attn_metadata(
        batch, BLOCK_SIZE, device, arange_block_indices=True
    )
    return builder.build(common_prefix_len=0, common_attn_metadata=common)


def _states(pool_size, device):
    conv_shape, temporal_shape = (
        MambaStateShapeCalculator.gated_delta_net_state_shape(
            1, H, HV, K, V, CONV_KERNEL, num_spec=0
        )
    )
    conv = torch.randn(pool_size, *conv_shape, dtype=torch.bfloat16, device=device) * 0.05
    ssm = torch.randn(pool_size, *temporal_shape, dtype=torch.float32, device=device) * 0.05
    return conv, ssm


def _weights(device):
    torch.manual_seed(0)
    A_log = torch.randn(HV, dtype=torch.float32, device=device) * 0.1
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device) * 0.1
    conv_weight = torch.randn(CONV_DIM, 1, CONV_KERNEL, dtype=torch.bfloat16, device=device) * 0.1
    conv_bias = torch.randn(CONV_DIM, dtype=torch.bfloat16, device=device) * 0.1
    return A_log, dt_bias, conv_weight, conv_bias


def test_two_slices_match_one_wide_call():
    device = torch.device("cuda")
    torch.manual_seed(0)
    vllm_config = _make_vllm_config()
    builder = _builder(vllm_config, device)

    mixed_qkv = torch.randn(TWO, CONV_DIM, dtype=torch.bfloat16, device=device) * 0.1
    a = torch.randn(TWO, HV, dtype=torch.bfloat16, device=device) * 0.1
    b = torch.randn(TWO, HV, dtype=torch.bfloat16, device=device) * 0.1
    A_log, dt_bias, conv_weight, conv_bias = _weights(device)

    with set_current_vllm_config(vllm_config):
        meta_wide = _meta(builder, TWO, TWO, device)
        meta_first = _meta(builder, SLICE, SLICE, device)
        meta_second = _meta(builder, TWO, SLICE, device)

    # The second slice must know it continues the first (ctx = 1024).
    assert meta_second.prefill_has_initial_state is not None
    assert bool(meta_second.prefill_has_initial_state[0]) is True, (
        "the second slice is told it has no initial state"
    )
    assert bool(meta_first.prefill_has_initial_state[0]) is False

    # Pools are sized from the indices the builder actually produced: a state
    # index that runs past the pool is a device-side assert inside the kernel,
    # not a test failure.
    indices = [
        int(m.non_spec_state_indices_tensor.max().item())
        for m in (meta_wide, meta_first, meta_second)
        if m.non_spec_state_indices_tensor is not None
    ]
    pool_size = max(indices) + 1
    conv0, ssm0 = _states(pool_size, device)

    # ---- one wide call -----------------------------------------------------
    conv_wide, ssm_wide = conv0.clone(), ssm0.clone()
    layer = _build_layer(
        vllm_config, conv_wide, ssm_wide, A_log, dt_bias, conv_weight, conv_bias
    )
    out_wide = _run_forward_core(layer, meta_wide, mixed_qkv, b, a, TWO)

    # ---- two slice calls, state threaded -----------------------------------
    conv_cut, ssm_cut = conv0.clone(), ssm0.clone()
    layer = _build_layer(
        vllm_config, conv_cut, ssm_cut, A_log, dt_bias, conv_weight, conv_bias
    )
    out_first = _run_forward_core(
        layer, meta_first, mixed_qkv[:SLICE], b[:SLICE], a[:SLICE], SLICE
    )
    # Same layer object and pools: the state the first call wrote is the state
    # the second call is told to resume from.
    out_second = _run_forward_core(
        layer, meta_second, mixed_qkv[SLICE:], b[SLICE:], a[SLICE:], SLICE
    )
    out_cut = torch.cat([out_first, out_second], dim=0)

    atol = rtol = 6e-2
    torch.testing.assert_close(out_cut, out_wide, atol=atol, rtol=rtol)
    torch.testing.assert_close(ssm_cut, ssm_wide, atol=atol, rtol=rtol)

    # ---- control: a cold second call must NOT match ------------------------
    conv_cold, ssm_cold = conv0.clone(), ssm0.clone()
    layer = _build_layer(
        vllm_config, conv_cold, ssm_cold, A_log, dt_bias, conv_weight, conv_bias
    )
    out_first = _run_forward_core(
        layer, meta_first, mixed_qkv[:SLICE], b[:SLICE], a[:SLICE], SLICE
    )
    ssm_cold.zero_()  # drop what the first call left behind
    meta_cold = _meta(builder, SLICE, SLICE, device)
    out_cold = _run_forward_core(
        layer, meta_cold, mixed_qkv[SLICE:], b[SLICE:], a[SLICE:], SLICE
    )
    with pytest.raises(AssertionError):
        torch.testing.assert_close(
            torch.cat([out_first, out_cold], dim=0), out_wide, atol=atol, rtol=rtol
        )
