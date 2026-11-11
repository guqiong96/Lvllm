# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN's super-chunk dispatch, and the call site that used to bypass it.

A super-chunk step stores one metadata object per slice under the layer key, and
``QwenGatedDeltaNetAttention.forward`` walks them (each slice under its own
forward context, in order, so the recurrent state chains). The Qwen3.5 model
called ``forward_cuda`` directly to pass a pre-quantized ``qkvz_input``, which
skipped that walk: measured 2026-11-11, the first 32K (SUB_M) prefill of qwen3.6
on 2x5060 Ti died at qwen_gdn_linear_attn.py:2442 with a bare AssertionError,
because the op found the raw list where it expects GDNAttentionMetadata.

No CUDA here: the dispatch is a type test plus offset arithmetic, so fakes for
the metadata and for ``_forward_method`` cover it.
"""

import torch

from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)

PREFIX = "model.layers.3.linear_attn"
OTHER = "model.layers.4.linear_attn"


class Meta:
    """Only the field the slicing code reads."""

    def __init__(self, num_actual_tokens):
        self.num_actual_tokens = num_actual_tokens


class Layer:
    def __init__(self, widths):
        self.widths = widths

    def forward(self, x):
        self.widths.append(x.shape[0])
        return x * 2


def make():
    layer = object.__new__(QwenGatedDeltaNetAttention)
    layer.prefix = PREFIX
    recorder = Layer([])
    layer._forward_method = recorder.forward
    return layer, recorder


def context(meta):
    return ForwardContext(
        no_compile_layers={}, attn_metadata=meta, slot_mapping={}
    )


def test_slices_are_walked_in_order():
    layer, rec = make()
    hidden = torch.arange(10, dtype=torch.float32).unsqueeze(1)
    with override_forward_context(context({PREFIX: [Meta(4), Meta(6)]})):
        assert layer.is_super_chunk_step()
        out = layer.forward(hidden)
    assert rec.widths == [4, 6], rec.widths
    assert torch.equal(out, hidden * 2)


def test_plain_step_is_one_pass():
    # Control: without a list the same code must run the layer once over the
    # whole batch, otherwise "sliced" would mean "always sliced".
    layer, rec = make()
    hidden = torch.arange(10, dtype=torch.float32).unsqueeze(1)
    with override_forward_context(context({PREFIX: Meta(10)})):
        assert not layer.is_super_chunk_step()
        out = layer.forward(hidden)
    assert rec.widths == [10], rec.widths
    assert torch.equal(out, hidden * 2)


def test_another_layer_s_plan_does_not_slice_this_one():
    # Control for the dispatch key: a list stored under a different layer is
    # that layer's plan, not this one's.
    layer, rec = make()
    hidden = torch.arange(10, dtype=torch.float32).unsqueeze(1)
    with override_forward_context(context({OTHER: [Meta(4), Meta(6)]})):
        assert not layer.is_super_chunk_step()
        out = layer.forward(hidden)
    assert rec.widths == [10], rec.widths
    assert torch.equal(out, hidden * 2)


def test_plan_that_does_not_cover_the_rows_is_refused():
    layer, _ = make()
    hidden = torch.arange(10, dtype=torch.float32).unsqueeze(1)
    with override_forward_context(context({PREFIX: [Meta(4), Meta(4)]})):
        try:
            layer.forward(hidden)
        except ValueError as exc:
            assert "plan covers" in str(exc), exc
        else:
            raise AssertionError("a short plan was accepted")


class FakeLayer:
    """The pair of entries gdn_forward_for_step chooses between."""

    def __init__(self, super_chunk):
        self.super_chunk = super_chunk
        self.calls = []

    def is_super_chunk_step(self):
        return self.super_chunk

    def forward(self, x):
        self.calls.append(("forward", x.shape[0], False))
        return x * 2

    def forward_cuda(self, x, qkvz_input=None):
        self.calls.append(("forward_cuda", x.shape[0], qkvz_input is not None))
        return x * 3


def test_step_helper_sends_a_super_chunk_step_through_forward():
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        gdn_forward_for_step,
    )

    layer = FakeLayer(super_chunk=True)
    x = torch.zeros(10, 1)
    out = gdn_forward_for_step(layer, x, qkvz_input="a whole-batch blob")
    # forward() must be the entry, and the whole-batch blob must not be passed
    # to a per-slice call.
    assert layer.calls == [("forward", 10, False)], layer.calls
    assert torch.equal(out, x * 2)


def test_step_helper_keeps_the_fused_input_on_a_plain_step():
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        gdn_forward_for_step,
    )

    layer = FakeLayer(super_chunk=False)
    x = torch.zeros(10, 1)
    out = gdn_forward_for_step(layer, x, qkvz_input="blob")
    assert layer.calls == [("forward_cuda", 10, True)], layer.calls
    assert torch.equal(out, x * 3)
