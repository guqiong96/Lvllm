# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The banding census reports on the model that runs super-chunk steps.

The census is the instrument that answers "which stage never consumed the plan"
without reading every layer by hand, and it only answers if a layer forward asks
it to run. A model that builds plans but never calls it looks identical to a
model with nothing wrong: silence. So these tests hold two things -- that the
instrument says something when a block is wider than a band and nothing when it
isn't, and that the decoder layers of both model families actually call it.
"""

import ast
from pathlib import Path

import pytest
import torch

from vllm.v1.worker.gpu import super_chunk_plan

INNER = 1024
TOTAL = 4096
SITE = "model.layers.2.attn"

# The census only files CUDA blocks, so this is a CUDA test by construction.
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the census reads CUDA blocks"
)


def _wide(rows: int = TOTAL) -> torch.Tensor:
    return torch.zeros(rows, 16, dtype=torch.bfloat16, device="cuda")


class _Plan:
    inner = INNER

    def __init__(self, total: int = TOTAL):
        self.bounds = [(lo, min(lo + INNER, total)) for lo in range(0, total, INNER)]


class _Ctx:
    def __init__(self, plan):
        self.super_chunk_plan = plan


@pytest.fixture(autouse=True)
def _fresh_reports(monkeypatch):
    monkeypatch.setattr(super_chunk_plan, "_CENSUS_REPORTED", set())
    monkeypatch.setattr(super_chunk_plan, "_BAND_REPORTED", set())
    monkeypatch.setattr("vllm.utils.lk_moe_env.super_chunk_census_enabled", lambda: True)
    monkeypatch.setattr("vllm.forward_context.get_forward_context", lambda: _Ctx(_Plan()))


@pytest.fixture
def sc_lines():
    """Messages the census emitted, read off its own logger.

    vLLM's logger config stops propagation, so sc_lines never sees these records.
    """
    import logging

    records: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = _Capture()
    logger = super_chunk_plan.logger
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield records
    logger.removeHandler(handler)
    logger.setLevel(level)


def _census_lines(records):
    return [m for m in records if "[sc-census]" in m]


def _band_lines(records):
    return [m for m in records if "[sc-band]" in m]


def test_wide_block_outside_the_cover_is_named(sc_lines):
    wide = _wide()
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    lines = _census_lines(sc_lines)
    assert len(lines) == 1, lines
    assert f"first seen at {SITE}" in lines[0]
    assert f"rows={TOTAL} inner={INNER}" in lines[0]
    assert f"{list(wide.shape)}" in lines[0], lines[0]
    assert "own=1 same-storage=0" in lines[0], lines[0]


def test_band_width_is_not_a_violation(sc_lines):
    keep = _wide(INNER); assert keep.numel()
    super_chunk_plan.report_banding(INNER, SITE, ())
    assert _census_lines(sc_lines) == []


def test_a_step_wide_stream_the_layer_hands_over_is_not_acused(sc_lines):
    whole = _wide()
    band = whole[2 * INNER : 3 * INNER]
    super_chunk_plan.report_banding(TOTAL, SITE, (band,))
    lines = _census_lines(sc_lines)
    assert lines and "own=0 same-storage=1" in lines[0], lines


def test_a_reference_step_says_so_instead_of_staying_quiet(sc_lines, monkeypatch):
    """plan=None is a verdict: a plain step, not an instrument that skipped."""
    monkeypatch.setattr(
        "vllm.forward_context.get_forward_context", lambda: _Ctx(None)
    )
    keep = _wide(); assert keep.numel()
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    assert _census_lines(sc_lines) == []
    assert _band_lines(sc_lines) and "no plan" in _band_lines(sc_lines)[0]


def test_a_disabled_loop_is_reported_as_unbanded(sc_lines, monkeypatch):
    monkeypatch.setattr(
        "vllm.utils.lk_moe_env.super_chunk_loops_disabled", lambda site: site == SITE
    )
    keep = _wide(); assert keep.numel()
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    assert "banded=False" in _census_lines(sc_lines)[0]
    assert "loop off" in _band_lines(sc_lines)[0]


LAYER_FILES = (
    "vllm/models/deepseek_v4/nvidia/model.py",
    "vllm/models/deepseek_v41/nvidia/model.py",
)


def _decoder_layer_body(rel: str) -> list[ast.AST]:
    path = Path(__file__).resolve().parents[3] / rel
    tree = ast.parse(path.read_text(), filename=rel)
    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        if not cls.name.endswith("DecoderLayer"):
            continue
        for fn in (n for n in cls.body if isinstance(n, ast.FunctionDef)):
            if fn.name == "forward":
                body = list(fn.body)
                if (
                    isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)
                ):
                    body.pop(0)
                return body
    raise AssertionError(f"no DecoderLayer.forward in {rel}")


@pytest.mark.parametrize("rel", LAYER_FILES)
def test_decoder_layer_reports_its_banding(rel: str):
    """A model that runs super-chunk steps has to ask the census to look."""
    called = [
        ast.unparse(node.func).rsplit(".", 1)[-1]
        for node in ast.walk(ast.Module(body=_decoder_layer_body(rel), type_ignores=[]))
        if isinstance(node, ast.Call)
    ]
    assert "report_banding" in called, rel


@pytest.mark.parametrize("rel", LAYER_FILES)
def test_banding_is_reported_before_the_layer_touches_anything(rel: str):
    """The census must see the step's entry widths, not a stage's leftovers.

    Once the layer has run, its own temporaries are live and the census cannot
    tell a leak from a stream, so the call has to be the first statement.
    """
    statement = _decoder_layer_body(rel)[0]
    assert isinstance(statement, ast.Expr), ast.unparse(statement)
    assert "report_banding" in ast.unparse(statement.value)


@pytest.mark.parametrize("rel", LAYER_FILES)
def test_reported_rows_are_the_step_and_not_a_number(rel: str):
    """The width has one home: the rows the layer was handed.

    A literal here reports a width the census then matches against the plan, so a
    step of another size is filed as banded or unbanded by luck.
    """
    body = _decoder_layer_body(rel)
    rows_arg = next(
        node.args[0]
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func).endswith("report_banding")
    )
    text = ast.unparse(rows_arg)
    assert isinstance(rows_arg, ast.Subscript), text
    assert isinstance(rows_arg.value, ast.Attribute), text
    assert rows_arg.value.attr == "shape", text
    assert isinstance(rows_arg.value.value, ast.Name), text


@pytest.mark.parametrize("rel", LAYER_FILES)
def test_site_names_the_layer_that_reports(rel: str):
    """Deduplication is per site, so a shared name hides every layer but one.

    The census answers "which layer first showed this block", and it files its
    findings by the site string it is given; naming the layer from its own prefix
    is what keeps a second layer's answer from being swallowed.
    """
    call = next(
        node
        for node in ast.walk(ast.Module(body=_decoder_layer_body(rel), type_ignores=[]))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func).endswith("report_banding")
    )
    site = ast.unparse(call.args[1])
    assert site.startswith("self."), site
