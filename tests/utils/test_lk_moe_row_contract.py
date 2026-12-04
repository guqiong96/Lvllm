# SPDX-License-Identifier: Apache-2.0
"""The pool-decode row contract, and the knobs that follow it (no CUDA).

A decoded row is summed twice: the GPU half takes the resident experts, the
host half the rest. Each half rounds its own intermediates, so unless the host
is told the staging the GPU kernels use -- NGK chunks of KS iterations -- the
same row answers differently depending on which half happened to own which of
its k experts. `set_row_contract` is how that pair is published; publishing it
changes numbers, so OFF must publish nothing, and the pair belongs with the
geometry that was launched rather than with one layer's initialization: it is
process global, and a draft layer (k=1) picks a different NGK than the main
layers (k=10) do.
"""

import ast
import pathlib

import pytest

import vllm.model_executor.layers.fused_moe.routed_experts as routed_experts
from vllm.utils import lk_moe_env

SOURCE = pathlib.Path(routed_experts.__file__)


def test_the_contract_publishes_the_pair_and_off_publishes_nothing(monkeypatch):
    monkeypatch.setattr(routed_experts, "_LK_POOL_ROW_CONTRACT", True)
    assert routed_experts.lk_row_contract(8, 10) == (8, 10)
    monkeypatch.setattr(routed_experts, "_LK_POOL_ROW_CONTRACT", False)
    assert routed_experts.lk_row_contract(8, 10) == (0, 0)


@pytest.mark.parametrize(
    "row_contract, explicit_sum, expected",
    [(None, None, False), ("1", None, True), (None, "1", True),
     ("1", "0", False), (None, "0", False)],
)
def test_explicit_sum_follows_the_contract_unless_it_is_named(
    monkeypatch, row_contract, explicit_sum, expected
) -> None:
    # LK_POOL_EXPLICIT_SUM on its own is an arithmetic A/B, not a configuration:
    # the staging has to be published for a row to be order-free.
    monkeypatch.setenv("LK_MOE_HYBRID_ENABLED", "1")
    monkeypatch.setenv("LK_POOL_ROW_CONTRACT", row_contract or "0")
    if explicit_sum is None:
        monkeypatch.delenv("LK_POOL_EXPLICIT_SUM", raising=False)
    else:
        monkeypatch.setenv("LK_POOL_EXPLICIT_SUM", explicit_sum)
    assert lk_moe_env.is_lk_pool_explicit_sum_enabled() is expected


def test_the_row_contract_is_off_unless_the_host_half_is_in_use(monkeypatch):
    monkeypatch.delenv("LK_MOE_HYBRID_ENABLED", raising=False)
    monkeypatch.setenv("LK_POOL_ROW_CONTRACT", "1")
    assert not lk_moe_env.is_lk_pool_row_contract_enabled()


def test_the_launch_publishes_from_the_geometry_it_then_launches():
    launch = next(
        n for n in ast.walk(ast.parse(SOURCE.read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == "_pool_decode_launch")
    published = [
        ast.unparse(c) for c in ast.walk(launch)
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
        and c.func.attr == "set_row_contract"]
    assert published, "the launch never publishes the pair it launches with"
    # ast.unparse quotes with single quotes, whatever the source used.
    assert any("geo['NGK']" in t and "geo['KS']" in t
               for t in published), published
