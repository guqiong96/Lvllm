# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which metadata a super-chunk stage of DeepseekV4 must run on (CPU only).

A super-chunk step carries one metadata per slice plus the step's own. The
slices exist for stages that carry per-slice state; DeepseekV4's attention,
indexer and fused KV insert have none -- the SWA window and the top-k indices are
functions of the absolute token position -- so they must run once on the step's
metadata, as Qwen4Exp's attention already does.

Measured 2026-12-08 on DeepSeek-V4-Flash / 2x5060Ti, walking slices instead:
every band read window lengths the last build of the step had written over its
own, and the KV insert recursion mistook a slice for a forward context and
skipped the insert, so a 1280-row step cached no KV at all and every layer's
window attention gathered zeros -- mean prompt logprob -10.9 instead of -1.3,
with the first 1024 rows of the same prompt already wrong.
"""

import ast
import inspect
import types

import pytest

from vllm.models.deepseek_v4 import attention as attention_module

SOURCE = inspect.getsource(attention_module)

# The stages that may walk slices, and the local holding the slice list.
STAGES = {
    "_sparse_indexer_and_attn": "own",
    "_fused_qnorm_rope_kv_insert": "_own",
}


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found")


def _slice_walker(fn: ast.FunctionDef) -> ast.If:
    """The `if isinstance(<list>, list):` block that walks the slices."""
    for node in ast.walk(fn):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (
            isinstance(test, ast.Call)
            and isinstance(test.func, ast.Name)
            and test.func.id == "isinstance"
            and isinstance(test.args[0], ast.Name)
            and isinstance(test.args[1], ast.Name)
            and test.args[1].id == "list"
        ):
            return node
    raise AssertionError("this stage no longer walks slices at all")


def _runs_whole_step_first(fn: ast.FunctionDef) -> bool:
    """True when the stage asks for the step's metadata before it walks bands."""
    walker = _slice_walker(fn)
    asked = [
        node.lineno
        for node in ast.walk(walker)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "whole_step_forward_context"
    ]
    walked = [
        node.lineno
        for node in ast.walk(walker)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "enumerate"
    ]
    assert asked, "no whole-step lookup in the slice branch"
    assert walked, "no band walk left to guard"
    return min(asked) < min(walked) and walker.lineno <= min(asked)


@pytest.mark.parametrize("stage", sorted(STAGES))
def test_a_stage_runs_the_whole_step_before_walking_bands(stage):
    tree = ast.parse(SOURCE)
    assert _runs_whole_step_first(_function(tree, stage)), (
        f"{stage} walks bands on per-slice metadata without first asking whether "
        "the step carries whole-step metadata"
    )


def test_the_checker_that_pins_that_is_not_vacuous():
    """The control on the checker itself: it has to reject a stage that walks
    bands before it asks, and accept one that asks first. Otherwise the test
    above could be satisfied by a checker that reports anything."""
    asks_first = """
def _stage(self, hidden_states):
    own = [1, 2]
    if isinstance(own, list):
        step = whole_step_forward_context(None, None)
        if step is not None:
            return
        for index, piece in enumerate(own):
            pass
"""
    walks_first = """
def _stage(self, hidden_states):
    own = [1, 2]
    if isinstance(own, list):
        for index, piece in enumerate(own):
            pass
        step = whole_step_forward_context(None, None)
"""
    assert _runs_whole_step_first(_function(ast.parse(asks_first), "_stage"))
    assert not _runs_whole_step_first(_function(ast.parse(walks_first), "_stage"))


def test_the_insert_recursion_is_never_handed_a_bare_slice():
    """A slice is not a forward context: the recursion reads its metadata
    argument as a mapping of layer names, and finds no insert otherwise."""
    fn = _function(ast.parse(SOURCE), "_fused_qnorm_rope_kv_insert")
    band_vars = {
        node.target.elts[1].id
        for node in ast.walk(fn)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Tuple)
        and len(node.target.elts) == 2
        and isinstance(node.target.elts[1], ast.Name)
    }
    assert band_vars, "the insert stage no longer walks bands"
    calls = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_fused_qnorm_rope_kv_insert"
    ]
    assert calls, "the band walk of the insert stage disappeared"
    for call in calls:
        metadata = call.args[3]
        assert not (
            isinstance(metadata, ast.Name) and metadata.id in band_vars
        ), "a stage was handed the slice object where a mapping belongs"


def test_the_checker_that_pins_the_recursion_argument_is_not_vacuous():
    """The control: the same source with the mapping reduced back to the bare
    slice must be reported, or the test above asserts nothing."""
    broken = SOURCE.replace(
        "{self.swa_cache_layer.prefix: _slice},", "_slice,", 1
    )
    assert broken != SOURCE, "the shape this guards has changed"
    fn = _function(ast.parse(broken), "_fused_qnorm_rope_kv_insert")
    band_vars = {
        node.target.elts[1].id
        for node in ast.walk(fn)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Tuple)
        and len(node.target.elts) == 2
        and isinstance(node.target.elts[1], ast.Name)
    }
    handed_the_slice = any(
        isinstance(call.args[3], ast.Name) and call.args[3].id in band_vars
        for call in ast.walk(fn)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "_fused_qnorm_rope_kv_insert"
    )
    assert handed_the_slice


def test_a_slice_that_is_not_a_mapping_is_not_read_as_a_profile_run():
    """The silent path itself: a metadata object is not None, so it must not
    reach the profile-run return."""
    obj = types.SimpleNamespace(
        n_local_heads=1,
        padded_heads=1,
        swa_cache_layer=types.SimpleNamespace(prefix="p"),
    )
    with pytest.raises(TypeError, match="mapping"):
        attention_module.DeepseekV4Attention._fused_qnorm_rope_kv_insert(
            obj, None, None, None, "not-a-mapping"
        )
