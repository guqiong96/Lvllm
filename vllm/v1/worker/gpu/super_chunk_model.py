# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the model forward one super-chunk slice at a time.

This is the model-level half of the super-chunk port: the scheduler admits up
to ``LK_GPU_PREFILL_SUB_M`` tokens in one step, and here the *whole* model
forward is executed once per ``inner``-sized slice, so every dense activation
(projections, MLP, residual stream) lives at inner width instead of the full
window. ``lk_moe`` is the exception — it still sees the whole window, which is
the point of the design.

The wrapper is model-agnostic by construction: it slices the arguments whose
leading dimension is the token axis or the request axis, passes everything else
through untouched, and concatenates the outputs (tensor, tuple, or
``IntermediateTensors``) back into token order.

Inside a slice the forward context carries single-valued metadata, so the
per-component loops that exist for the case without model-level slicing see a
plain batch and do nothing extra.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import torch

from vllm.forward_context import (
    get_forward_context,
    override_forward_context,
    slice_forward_context,
)
from vllm.sequence import IntermediateTensors

__all__ = [
    "cat_model_output",
    "model_slicing_enabled",
    "run_super_chunk_model",
    "slice_model_inputs",
]


def model_slicing_enabled() -> bool:
    """Whether a wide prefill runs the whole model one slice at a time.

    On (default): dense projections, MLP and residual stream never materialise
    at the full window, but lk_moe is then called once per slice, so its
    once-per-layer staging of SGLang is not preserved.

    Off (`LK_SUPER_CHUNK_MODEL_SLICE=0`): the model runs once at the full
    window and only the components that read the plan metadata walk the slices
    (attention, recurrent layers, model-level indexers); lk_moe then stages the
    whole window once per layer.
    """
    return os.environ.get("LK_SUPER_CHUNK_MODEL_SLICE", "1") != "0"


def _token_axis(value: Any, num_tokens: int) -> bool:
    return (
        isinstance(value, torch.Tensor)
        and value.dim() >= 1
        and value.shape[0] == num_tokens
    )


def _request_axis(value: Any, num_reqs: int) -> bool:
    return (
        num_reqs > 0
        and isinstance(value, torch.Tensor)
        and value.dim() >= 1
        and value.shape[0] == num_reqs
    )


def slice_model_inputs(
    model_inputs: dict[str, Any],
    lo: int,
    hi: int,
    r_lo: int,
    r_hi: int,
    num_tokens: int,
    num_reqs: int,
) -> dict[str, Any]:
    """Cut the token axis and the request axis of one forward's arguments.

    A leading dimension equal to the batch's token count is the token axis; a
    leading dimension equal to its request count is the request axis (lookback
    windows, per-request state). Everything else is batch-wide and shared.
    """
    sliced: dict[str, Any] = {}
    for name, value in model_inputs.items():
        if isinstance(value, IntermediateTensors):
            sliced[name] = IntermediateTensors(
                {
                    key: tensor[lo:hi] if _token_axis(tensor, num_tokens) else tensor
                    for key, tensor in value.tensors.items()
                }
            )
        elif _token_axis(value, num_tokens):
            sliced[name] = value[lo:hi]
        elif _request_axis(value, num_reqs):
            sliced[name] = value[r_lo:r_hi]
        else:
            sliced[name] = value
    return sliced


def cat_model_output(parts: list[Any]) -> Any:
    """Concatenate per-slice outputs back into one batch, in token order."""
    first = parts[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(parts, dim=0)
    if isinstance(first, IntermediateTensors):
        return IntermediateTensors(
            {
                key: cat_model_output([part.tensors[key] for part in parts])
                for key in first.tensors
            }
        )
    if isinstance(first, tuple):
        return tuple(
            cat_model_output([part[index] for part in parts])
            for index in range(len(first))
        )
    if isinstance(first, list):
        return [cat_model_output([part[index] for part in parts])
                for index in range(len(first))]
    if first is None:
        return None
    raise TypeError(
        "super-chunk model output cannot be concatenated: "
        f"{type(first).__name__}"
    )


def run_super_chunk_model(
    call: Callable[[dict[str, Any]], Any],
    model_inputs: dict[str, Any],
    plan: Any,
) -> Any:
    """Call ``call`` once per plan slice and return the concatenated output.

    ``call`` receives the sliced argument dict and must execute one forward
    (eager, piecewise graph, or ubatch runner — the caller decides). Slices run
    in order: slice c writes the KV that slice c+1 of every layer reads.
    """
    ctx = get_forward_context()
    parts: list[Any] = []
    for index, (lo, hi) in enumerate(plan):
        r_lo, r_hi = plan.req_bounds[index]
        sliced = slice_model_inputs(
            model_inputs, lo, hi, r_lo, r_hi, plan.num_tokens, plan.num_reqs
        )
        with override_forward_context(slice_forward_context(ctx, index)):
            parts.append(call(sliced))
    return cat_model_output(parts)
