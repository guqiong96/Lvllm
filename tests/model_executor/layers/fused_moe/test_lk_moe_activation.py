# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The activation a checkpoint declares is the one lk_moe computes (no CUDA).

lk_moe selects the function from one int (``moe_v2_base.h``: 0 silu, 1
swigluoai, 2 relu2, 3 situ, 4 gelu_tanh) and reads two scalars beside it.
An activation this side does not name is not an error there -- it computes
silu, which is what every layer used before the type existed, so the mistake
is invisible in a loss curve and visible in the logits.

Situ names its two softcaps on the MoE config rather than on the swiglu
scalars every other path uses, so the pair has to be moved explicitly, and a
checkpoint that did not name them must stop here.
"""

from types import SimpleNamespace

import pytest

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.routed_experts import (
    RoutedExperts,
    lk_activation_type,
)


def _layer(activation_type, **scalars):
    """The attributes `_fill_lk_activation` reads, nothing else."""
    return SimpleNamespace(
        layer_name="model.layers.0.mlp.experts",
        activation_type=activation_type,
        swiglu_alpha=scalars.get("alpha"),
        swiglu_limit=scalars.get("limit"),
        moe_config=SimpleNamespace(
            activation_situ_beta=scalars.get("situ_beta"),
            activation_situ_linear_beta=scalars.get("situ_linear_beta"),
        ),
    )


def _config():
    # lk_moe's own defaults (moe_v2_base.h), so an unset field reads as unset.
    return SimpleNamespace(activation_type=-1, swiglu_alpha=1.702, swiglu_limit=0.0)


def _fill(activation_type, **scalars):
    cfg = _config()
    RoutedExperts._fill_lk_activation(_layer(activation_type, **scalars), cfg)
    return cfg


@pytest.mark.parametrize(
    "activation, gated, expected",
    [
        (MoEActivation.SILU, True, 0),
        (MoEActivation.SWIGLUOAI, True, 1),
        (MoEActivation.SWIGLUOAI_UNINTERLEAVE, True, 1),
        (MoEActivation.SITU, True, 3),
        (MoEActivation.GELU_TANH, True, 4),
        (MoEActivation.GELU, True, 4),
        (MoEActivation.RELU2, False, 2),
        (MoEActivation.SILU_NO_MUL, False, 2),
        (MoEActivation.GELU_TANH_NO_MUL, False, 2),
    ],
)
def test_activation_named_by_the_checkpoint_is_the_type_lk_moe_gets(
    activation: MoEActivation, gated: bool, expected: int
) -> None:
    assert lk_activation_type(activation, gated) == expected


def test_situ_betas_reach_lk_moe_as_alpha_and_limit() -> None:
    # The library has no situ-specific fields: alpha is the gate softcap and
    # limit the up-half linear beta.
    cfg = _fill(3, situ_beta=4.0, situ_linear_beta=25.0, alpha=None, limit=None)
    assert (cfg.activation_type, cfg.swiglu_alpha, cfg.swiglu_limit) == (3, 4.0, 25.0)


def test_situ_without_a_softcap_from_the_checkpoint_raises() -> None:
    for missing in (
        {"situ_linear_beta": 25.0},
        {"situ_beta": 4.0},
        {},
    ):
        with pytest.raises(ValueError, match="activation_situ_beta"):
            _fill(3, **missing)


def test_gelu_tanh_passes_no_activation_scalars() -> None:
    # Type 4 is gelu_tanh(gate) * up: it has no softcap, so nothing may be
    # handed over that would look like one.
    cfg = _fill(4, alpha=1.702, limit=7.0)
    assert cfg.activation_type == 4
    assert (cfg.swiglu_alpha, cfg.swiglu_limit) == (1.702, 0.0)


def test_silu_layer_hands_over_the_scalars_it_was_given() -> None:
    cfg = _fill(0, alpha=1.702, limit=7.0)
    assert (cfg.activation_type, cfg.swiglu_alpha, cfg.swiglu_limit) == (0, 1.702, 7.0)
