# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The instrument runs in a forward, where no VllmConfig context is set.

Every test here calls an instrument entry point the way a served step does: the
forward context is installed and nothing else is. An entry point that asks the
config for its geometry raises here, which is the failure the boot of 2026-12-12
showed -- the census quoted the promise with ``get_current_vllm_config()``, a
context that exists while a model is built and not while a step runs, so the
first wide step died in the layer that was only trying to report.

A test that stubs the helper cannot see this class of bug, so nothing here stubs
the number: it is recorded through the setter the worker uses.
"""

import contextlib

import pytest
import torch

import vllm
import vllm.forward_context as forward_context
from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
    _run_resident_moe_impl,
)
from vllm.v1.worker.gpu import super_chunk_plan
from vllm.v1.worker.gpu.sample import prompt_logprob

INNER = 1024
ROWS = 4 * INNER
SITE = "model.layers.0"
PROMISE = 1 << 30


def _plan(total: int = ROWS):
    return super_chunk_plan.plan_from_num_scheduled_tokens([total], INNER)


@contextlib.contextmanager
def _served_forward(plan):
    """A forward context and nothing else, which is what execute_model gives."""
    ctx = forward_context.ForwardContext(
        no_compile_layers={}, attn_metadata={}, slot_mapping={}
    )
    ctx.super_chunk_plan = plan
    previous = forward_context._forward_context
    forward_context._forward_context = ctx
    try:
        yield ctx
    finally:
        forward_context._forward_context = previous


@pytest.fixture(autouse=True)
def _no_config_and_a_recorded_promise(monkeypatch):
    monkeypatch.setattr(super_chunk_plan, "_PROMISED_PEAK_BYTES", [])
    monkeypatch.setattr(super_chunk_plan, "_CENSUS_REPORTED", set())
    monkeypatch.setattr(super_chunk_plan, "_BIGS_REPORTED", set())
    monkeypatch.setattr(super_chunk_plan, "_BAND_REPORTED", set())
    monkeypatch.setattr(super_chunk_plan, "_BAND_WIDEST", {})
    monkeypatch.setattr(super_chunk_plan, "_STEP_STREAMS", ())
    monkeypatch.setattr(
        "vllm.utils.lk_moe_env.super_chunk_census_enabled", lambda: True
    )
    assert super_chunk_plan._promised_peak_bytes() is None


def test_the_layer_line_survives_a_step_that_promised_nothing(monkeypatch):
    """No recorded promise is a fact to print, not a reason to end the step."""
    with _served_forward(_plan()):
        super_chunk_plan.report_banding(ROWS, SITE, ())


def test_the_layer_line_survives_a_step_with_a_recorded_promise():
    super_chunk_plan.set_promised_peak_bytes(PROMISE)
    with _served_forward(_plan()):
        super_chunk_plan.report_banding(ROWS, SITE, ())
    assert super_chunk_plan._promised_peak_bytes() == PROMISE


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA blocks")
def test_the_wide_block_scan_survives_a_step_without_the_config():
    super_chunk_plan.set_promised_peak_bytes(1 << 20)
    wide = torch.zeros(ROWS, 5120, dtype=torch.bfloat16, device="cuda")
    with _served_forward(_plan()):
        super_chunk_plan.report_banding(ROWS, SITE, ())
    assert wide.numel()


def test_the_band_verdict_and_the_site_line_need_no_config():
    plan = _plan()
    assert super_chunk_plan.band_bounds(plan, ROWS, SITE) is not None
    assert super_chunk_plan.band_bounds(None, ROWS, f"{SITE}.ffn") is None
    super_chunk_plan.report_site_width(f"{SITE}.ffn", ROWS, INNER, 4)
    super_chunk_plan.report_site_width(f"{SITE}.ffn", INNER, INNER, 1)
    super_chunk_plan.report_site_width(f"{SITE}.ffn", ROWS, 0, 1)


def test_the_walked_moe_reports_without_the_config():
    class Runner:
        class routed_experts:
            moe_batch_size = INNER
            layer_name = f"{SITE}.ffn.experts"

    hidden = torch.arange(2 * INNER + 1, dtype=torch.float32).unsqueeze(1)
    out = _run_resident_moe_impl(Runner(), lambda x: x * 2.0, hidden)
    assert torch.equal(out, hidden * 2.0)


def test_the_prompt_logprob_budget_line_need_no_config():
    prompt_logprob.note_logits_budget(torch.zeros(8, 1024), 8)


def test_a_served_step_with_no_plan_says_its_width_and_carries_on():
    with _served_forward(None):
        super_chunk_plan.report_banding(ROWS, SITE, ())


def test_no_forward_time_code_in_our_tree_asks_for_the_config():
    """A call to get_current_vllm_config() inside a forward is a crash on schedule.

    Checked here rather than by hand because the shape is invisible in review: the
    line works in every test (which builds models, so the context is set) and dies
    on the first step that reaches it. A call inside ``try`` that catches the
    config's AssertionError is treated as guarded, the way the engram's one-shot
    page-cache drop does it.
    """
    import ast
    from pathlib import Path

    root = Path(vllm.__file__).parent
    scope = [
        root / "models" / "deepseek_v4",
        root / "models" / "deepseek_v41",
        root / "models" / "qwen4_exp",
        root / "model_executor" / "layers",
        root / "v1" / "worker",
        root / "utils",
    ]
    offenders: list[str] = []
    seen_files = 0
    asked_total = 0
    for base in scope:
        assert base.is_dir(), f"the scan walks nothing at {base}"
        for path in sorted(base.rglob("*.py")):
            try:
                tree = ast.parse(path.read_text(), filename=str(path))
            except (SyntaxError, UnicodeDecodeError):
                continue
            seen_files += 1
            funcs: list[tuple[str, ast.FunctionDef]] = [
                (fn.name, fn)
                for cls in ast.walk(tree)
                if isinstance(cls, ast.ClassDef)
                for fn in cls.body
                if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
            ] + [
                (fn.name, fn)
                for fn in tree.body
                if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            guarded: set[int] = set()
            for node in ast.walk(tree):
                if not isinstance(node, ast.Try):
                    continue
                if not any("AssertionError" in ast.unparse(h) for h in node.handlers):
                    continue
                guarded.update(id(c) for sub in node.body for c in ast.walk(sub))
            forward_bodies = [
                fn for name, fn in funcs if name == "forward" or name.endswith("_forward")
            ]
            used_by_forward = {
                ast.unparse(c.func).rsplit(".", 1)[-1]
                for fn in forward_bodies
                for c in ast.walk(fn)
                if isinstance(c, ast.Call)
            }
            # One entry per function: two classes in a file both named forward
            # must not overwrite each other's answer.
            for name, fn in funcs:
                calls = [
                    c
                    for c in ast.walk(fn)
                    if _config_calls(c) and id(c) not in guarded
                ]
                if not calls:
                    continue
                asked_total += len(calls)
                if (
                    name == "forward"
                    or name.endswith("_forward")
                    or name in used_by_forward
                ):
                    offenders.append(
                        f"{path.relative_to(root)}:{calls[0].lineno} {name}()"
                    )
    # A scan that read nothing passes, so its coverage is part of the assertion.
    assert seen_files > 400, seen_files
    assert asked_total > 20, asked_total
    assert not offenders, offenders


def _config_calls(node) -> bool:
    import ast

    return isinstance(node, ast.Call) and ast.unparse(node.func).rsplit(
        ".", 1
    )[-1] == "get_current_vllm_config"
