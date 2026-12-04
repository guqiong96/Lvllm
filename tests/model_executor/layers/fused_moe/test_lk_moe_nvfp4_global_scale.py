# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which nvfp4 checkpoint needs its global scale inverted, and where that is decided.

The kernel takes ONE global-scale argument, but the two nvfp4 checkpoint formats
store different numbers in the same tensor: compressed-tensors stores the
reciprocal of what modelopt stores. Getting that backwards is not an error
anywhere -- the layer runs, and every expert output is off by the square of a
scale -- so the rule gets a name, and these cases pin the rule, the place it is
applied, and that it has exactly one home.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from vllm.model_executor.layers.fused_moe.routed_experts import (
    _uses_reciprocal_nvfp4_global_scale,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4 import (  # noqa: E501
    CompressedTensorsW4A4Nvfp4MoEMethod,
)
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE

SOURCE = Path(
    __import__(
        "vllm.model_executor.layers.fused_moe.routed_experts", fromlist=["__file__"]
    ).__file__
)

# Both formats reach the same code path, so neither may be missing here.
COMPRESSED_TENSORS = object.__new__(CompressedTensorsW4A4Nvfp4MoEMethod)
MODELOPT = object.__new__(ModelOptNvFp4FusedMoE)


def _function(name: str, source: str | None = None) -> ast.FunctionDef:
    tree = ast.parse(SOURCE.read_text() if source is None else source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} is not in the module any more")


def _reciprocated_names(function: ast.FunctionDef) -> set[str]:
    """Names the function assigns as the reciprocal of themselves."""
    found = set()
    for node in ast.walk(function):
        if not isinstance(node, ast.Assign):
            continue
        value = node.value
        if not (isinstance(value, ast.BinOp)
                and isinstance(value.op, ast.Div)
                and isinstance(value.left, ast.Constant)
                and float(value.left.value) == 1.0
                and isinstance(value.right, ast.Name)):
            continue
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        found.update(t for t in targets if t == value.right.id)
    return found


def test_the_formats_are_not_in_each_others_family():
    assert not issubclass(CompressedTensorsW4A4Nvfp4MoEMethod, ModelOptNvFp4FusedMoE)
    assert not issubclass(ModelOptNvFp4FusedMoE, CompressedTensorsW4A4Nvfp4MoEMethod), (
        "one format is a subclass of the other, so the rule below cannot say "
        "which number the checkpoint holds")


def test_the_rule_names_the_format_that_stores_the_reciprocal():
    assert _uses_reciprocal_nvfp4_global_scale(COMPRESSED_TENSORS) is True
    assert _uses_reciprocal_nvfp4_global_scale(MODELOPT) is False


def test_a_subclass_keeps_its_formats_rule():
    class FromCompressedTensors(CompressedTensorsW4A4Nvfp4MoEMethod):
        pass

    class FromModelOpt(ModelOptNvFp4FusedMoE):
        pass

    assert _uses_reciprocal_nvfp4_global_scale(object.__new__(FromCompressedTensors))
    assert not _uses_reciprocal_nvfp4_global_scale(object.__new__(FromModelOpt)), (
        "a modelopt-derived method was told to invert scales it does not invert")


def test_the_reciprocal_is_taken_for_both_global_scales():
    body = _function("_process_nvfp4")
    assert _reciprocated_names(body) == {
        "w13_weight_global_scale",
        "w2_weight_global_scale",
    }, (
        "the gate-up and down global scales must be inverted together: the "
        f"function inverts {_reciprocated_names(body)}")


def test_the_reader_notices_a_half_inverted_function():
    # Control for the case above: what it must report, and what it must not.
    production = _reciprocated_names(_function("_process_nvfp4"))
    half = _function(
        "_process_nvfp4",
        source=(
            "def _process_nvfp4(need):\n"
            "    w13_weight_global_scale = 1.0 / w13_weight_global_scale\n"
            "    w2_weight_scale = 1.0 / w2_weight_scale\n"
            "    other = other * 2\n"
        ),
    )
    assert _reciprocated_names(half) == {
        "w13_weight_global_scale",
        "w2_weight_scale",
    }, "the scan reports a scale it should not, or misses one it should see"
    assert _reciprocated_names(half) != production, (
        "the decoy is indistinguishable from production, so the case above is "
        "not checking anything")


def test_the_decision_has_one_home_at_the_dispatch():
    """The branch that reaches the nvfp4 path asks the rule, it does not restate it."""
    dispatch = _function("_do_process_weights_after_loading")
    calls = [
        node for node in ast.walk(dispatch)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "_process_nvfp4"
    ]
    assert len(calls) == 1, f"the nvfp4 path is entered from {len(calls)} places"
    args = calls[0].args
    assert len(args) == 1, (
        "the reciprocal argument is missing, so a format defaults to the other "
        "one's number")
    assert isinstance(args[0], ast.Call) and getattr(
        args[0].func, "id", ""
    ) == "_uses_reciprocal_nvfp4_global_scale", (
        "the dispatch decides the reciprocal itself: the rule then has two homes")
