# SPDX-License-Identifier: Apache-2.0
"""Pool membership has to be claimed before anything asks who is a member (no CUDA).

`is_lk_pool_layer()` answers from the registry, and the layer claims its cell in
the same `__init__`.  Claim-after-ask is not a crash and not a warning: the layer
simply reports "not a member", the GPU half of pool decode never arms, and every
decoded row goes to the host -- a throughput loss with no error anywhere, which
is why the order is written down as a test instead of trusted in code.

The registry check below is the control that makes the order check mean
something: it shows asking first really does answer False.
"""

import ast
import pathlib

import pytest

from vllm.utils import lk_moe_env

SOURCE = pathlib.Path(
    __import__(
        "vllm.model_executor.layers.fused_moe.routed_experts",
        fromlist=["routed_experts"],
    ).__file__
)

MAIN = "language_model.model.layers.0.mlp.experts"


def _init_body():
    return next(
        n for n in ast.walk(ast.parse(SOURCE.read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )


def _lineno_of(body, node) -> int:
    return node.lineno


def _claims(body):
    """Where the layer claims its census cell."""
    return [
        _lineno_of(body, c) for c in ast.walk(body)
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
        and c.func.id == "regist_lk_pool_member"
    ]


def _asks(body):
    """Where it reads membership (and anything derived from it)."""
    out = []
    for node in ast.walk(body):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if (isinstance(target, ast.Attribute)
                    and target.attr in ("is_pool_layer", "pool_decode")):
                out.append(_lineno_of(body, node))
    return out


def test_membership_is_claimed_before_anything_asks_who_is_a_member():
    body = _init_body()
    claims, asks = _claims(body), _asks(body)
    assert claims, "no layer claims a census cell in __init__ at all"
    assert asks, "nothing derives membership in __init__ to check against"
    assert min(claims) < min(asks), (
        f"the census claim is at line {min(claims)} but membership is read at "
        f"{min(asks)}: the first ask sees an empty registry")


@pytest.fixture
def clean_registry():
    saved = dict(lk_moe_env._pool_ids)
    main = list(lk_moe_env._pool_main_layers)
    draft = list(lk_moe_env._pool_draft_layers)
    lk_moe_env._pool_ids.clear()
    lk_moe_env._pool_main_layers.clear()
    lk_moe_env._pool_draft_layers.clear()
    yield
    lk_moe_env._pool_ids.clear()
    lk_moe_env._pool_ids.update(saved)
    lk_moe_env._pool_main_layers[:] = main
    lk_moe_env._pool_draft_layers[:] = draft


def test_asking_before_claiming_really_does_answer_not_a_member(clean_registry,
                                                                monkeypatch):
    # The control for the order check: if asking first answered True, the order
    # would not matter and the check above would be decoration.
    monkeypatch.setenv("LK_MOE_HYBRID_ENABLED", "1")
    monkeypatch.setenv("LK_POOL_SLOTS", "16")
    assert lk_moe_env.is_lk_pool_layer(MAIN) is False
    lk_moe_env.regist_lk_pool_member(MAIN, "qwen3_next")
    assert lk_moe_env.is_lk_pool_layer(MAIN) is True


def test_the_gpu_half_needs_both_the_knob_and_membership(clean_registry,
                                                         monkeypatch):
    monkeypatch.setenv("LK_MOE_HYBRID_ENABLED", "1")
    monkeypatch.setenv("LK_POOL_SLOTS", "16")
    monkeypatch.delenv("LK_POOL_DECODE", raising=False)
    # Member, knob on: on.
    lk_moe_env.regist_lk_pool_member(MAIN, "qwen3_next")
    assert lk_moe_env.is_lk_pool_decode_enabled() is True
    # Knob named off: off, membership notwithstanding.
    monkeypatch.setenv("LK_POOL_DECODE", "0")
    assert lk_moe_env.is_lk_pool_decode_enabled() is False
    # Knob on, no membership (a GPU-resident layer, or one the registry never
    # saw): the layer must not arm a half whose rows it does not own.
    monkeypatch.setenv("LK_POOL_DECODE", "1")
    assert lk_moe_env.is_lk_pool_layer(MAIN) is True
    assert lk_moe_env.is_lk_pool_layer("mtp.layers.9.mlp.experts") is False
