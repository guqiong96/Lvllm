# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable

import regex as re
import torch

from vllm.config import SpeculativeConfig
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_layer_skipped,
)

_CONTEXT_WKV_RE = re.compile(r"^mtp\.(\d+)\.attn\.wkv\.(.+)$")


def needs_mtp_hidden_buffer(spec_config: SpeculativeConfig | None) -> bool:
    """Whether the drafter reads the target's pre-hc_head residual buffer, which
    stands in for its final hidden states (aux-state drafters like DSpark don't).
    """
    return (
        spec_config is not None
        and spec_config.uses_target_hidden_states
        and not spec_config.uses_aux_hidden_states
    )


def stash_mtp_target_hidden_states(buffer: torch.Tensor | None, rows: torch.Tensor) -> None:
    """Record a step's pre-hc_head rows for the drafter, one band at a time.

    The buffer holds one row per token of a step and is a persistent allocation
    on purpose: the drafter gathers by absolute row and a captured draft graph
    bakes the address, so handing out the step's own tensor would read stale
    memory. Each band copies a view of the tensor the layers already left, so no
    second copy of the step appears; rows that overflow the buffer mean a stage
    wider than the forward that reserves it, which is refused, not widened.
    """
    if buffer is None:
        return
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.v1.worker.gpu.super_chunk_plan import token_axis_bands

    bands = (
        token_axis_bands(get_forward_context(), rows.shape[0])
        if is_forward_context_available()
        else None
    ) or [(0, rows.shape[0])]
    for lo, hi in bands:
        if hi > buffer.shape[0]:
            raise NotImplementedError(
                f"The MTP hand-off reaches row {hi} of its {buffer.shape[0]} rows: "
                "a super-chunk step has to size this by the widest forward it can "
                "be handed to, and its bands are where that width comes from."
            )
        part = rows[lo:hi]
        buffer[lo:hi].copy_(part if part.ndim == 2 else part.flatten(1))


def context_wkv_quant_config(
    quant_config: QuantizationConfig | None, wkv_prefix: str
) -> QuantizationConfig | None:
    """Quant config of the DSpark stacked context WKV projection: `None` when
    the checkpoint leaves the draft WKV at `wkv_prefix` unquantized."""
    ignored_layers = getattr(quant_config, "ignored_layers", None)
    if (
        quant_config is not None
        and ignored_layers
        and hasattr(quant_config, "ignored_layers_match_mode")
        and is_layer_skipped(
            prefix=wkv_prefix,
            ignored_layers=ignored_layers,
            fused_mapping=quant_config.packed_modules_mapping,
            match_mode=quant_config.ignored_layers_match_mode,
        )
    ):
        return None
    return quant_config


def duplicate_context_wkv_weights(
    weights: Iterable[tuple[str, torch.Tensor]], num_layers: int
) -> Iterable[tuple[str, torch.Tensor]]:
    """Load every draft layer's WKV into the cross-layer projection."""
    for name, weight in weights:
        yield name, weight
        match = _CONTEXT_WKV_RE.fullmatch(name)
        if match is None:
            continue
        layer_idx = int(match.group(1))
        if layer_idx >= num_layers:
            continue
        stacked_weight = weight.detach()
        stacked_weight.shard_id = layer_idx
        yield f"context_wkv_proj.{match.group(2)}", stacked_weight
