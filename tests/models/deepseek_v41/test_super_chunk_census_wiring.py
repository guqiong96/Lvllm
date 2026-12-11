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


def _wide(rows: int = TOTAL, cols: int = 16) -> torch.Tensor:
    return torch.zeros(rows, cols, dtype=torch.bfloat16, device="cuda")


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
    monkeypatch.setattr(super_chunk_plan, "_STEP_STREAMS", ())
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


LAYER_FILES = MODEL_FILES = (
    "vllm/models/deepseek_v4/nvidia/model.py",
    "vllm/models/deepseek_v41/nvidia/model.py",
)


def _decoder_layer_forward(rel: str) -> ast.FunctionDef:
    path = Path(__file__).resolve().parents[3] / rel
    tree = ast.parse(path.read_text(), filename=rel)
    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        if not cls.name.endswith("DecoderLayer"):
            continue
        for fn in (n for n in cls.body if isinstance(n, ast.FunctionDef)):
            if fn.name == "forward":
                return fn
    raise AssertionError(f"no DecoderLayer.forward in {rel}")


def _decoder_layer_body(rel: str) -> list[ast.AST]:
    body = list(_decoder_layer_forward(rel).body)
    if (
        isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body.pop(0)
    return body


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


class _Streams:
    """A holder, so the census has something to name."""

    def __init__(self, routed: torch.Tensor):
        self.routed = routed


def test_an_attribute_holding_a_wide_block_is_named(sc_lines):
    holder = _Streams(wide := _wide(cols=32))
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    lines = _census_lines(sc_lines)
    assert len(lines) == 1, lines
    assert "_Streams.routed" in lines[0], lines[0]
    assert f"{list(holder.routed.shape)}" in lines[0], lines[0]


def test_an_open_moe_reduction_is_covered_by_its_parts(sc_lines):
    """A stream handed over un-reduced is the same streams, in a wrapper."""
    from vllm.model_executor.layers.fused_moe.moe_output import MoEOutput

    out = MoEOutput(routed=_wide(cols=48), shared_output=_wide(cols=64))
    super_chunk_plan.report_banding(TOTAL, SITE, (out,))
    lines = _census_lines(sc_lines)
    assert lines and "own=0" in lines[0], lines


def test_an_unfinalized_moe_reduction_is_covered_by_its_output(sc_lines):
    from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput

    out = UnfinalizedMoEOutput(
        gemm2_permuted=_wide(cols=80),
        expert_weights=torch.ones(TOTAL, 8, device="cuda"),
        expanded_idx_to_permuted_idx=torch.zeros(
            TOTAL, 8, dtype=torch.int32, device="cuda"
        ),
    )
    super_chunk_plan.report_banding(TOTAL, SITE, (out,))
    lines = _census_lines(sc_lines)
    assert lines and "own=0" in lines[0], lines


def test_a_cover_entry_that_is_not_a_known_stream_is_an_error(sc_lines):
    """Silence here would file the layer's own stream as a stage that skipped."""
    keep = _wide(cols=96); assert keep.numel()
    with pytest.raises(AssertionError):
        super_chunk_plan.report_banding(TOTAL, SITE, (("not", "a", "stream"),))


@pytest.mark.parametrize("rel", LAYER_FILES)
def test_the_layer_covers_the_streams_it_hands_over(rel: str):
    """A whole-step stream the layer received but did not name is filed by the
    census as one that never saw the plan, and an entry naming nothing but itself
    covers no stream at all.
    """
    forward = _decoder_layer_forward(rel)
    params = {arg.arg for arg in forward.args.args[1:]}
    call = next(
        node
        for node in ast.walk(ast.Module(body=_decoder_layer_body(rel), type_ignores=[]))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func).endswith("report_banding")
    )
    named = {ast.unparse(entry) for entry in call.args[2].elts}
    assert named <= params, (sorted(named - params), rel)
    assert forward.args.args[1].arg in named, (forward.args.args[1].arg, rel)


def test_a_block_held_by_a_local_is_named_by_it(sc_lines):
    """The stack is a holder too: gc does not report a frame's fast locals.

    A stage that stops looping leaves its band in a local, so naming locals is
    what turns "one wide block" into "the block this frame is holding".
    """
    survivor = _wide(cols=112)
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    lines = _census_lines(sc_lines)
    assert len(lines) == 1, lines
    assert "local:survivor" in lines[0], lines[0]
    assert f"{list(survivor.shape)}" in lines[0], lines[0]


def test_the_census_scan_is_not_reported_as_a_holder(sc_lines):
    """The scan references every block, so it must never be the answer.

    Naming that list is what turned a per-layer verdict into hundreds of lines of
    indices, and it makes the instrument measure itself.
    """
    keep = _wide(cols=128)
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    lines = _census_lines(sc_lines)
    assert len(lines) == 1, lines
    table = lines[0].split(" | ", 1)[1]
    assert "local:keep" in table, table
    assert not any(
        part.split("<", 1)[1].startswith("list[")
        for part in table.split()
        if "<" in part
    ), table


def test_a_holder_is_not_part_of_what_has_already_been_reported(sc_lines):
    """The same block at the same layer is one finding, whoever holds it now.

    Deduplicating on the holder turns one leak into a line per frame that happens
    to be running, and the report stops being a list of findings.
    """
    keeper = _Streams(_wide(cols=144))
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    also = keeper.routed
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    lines = _census_lines(sc_lines)
    assert len(lines) == 1, lines
    assert also.numel() and keeper.routed.numel()


def test_an_excluded_container_is_not_named_even_when_it_has_a_name(sc_lines):
    """Naming a holder is skipped exactly for the containers the census hands back.

    The scan references every block, and a rule that only drops anonymous lists
    would still blame the scan the moment its list got a name.
    """
    block = _wide(cols=160)
    registry = [block]
    named = super_chunk_plan._block_holders(block)
    assert "local:registry.list[0]" in named, named
    skipped = super_chunk_plan._block_holders(block, skip=(registry,))
    assert "registry" not in skipped, skipped
    assert block.numel()


def test_a_declared_step_stream_is_not_a_violation(sc_lines):
    """What the model owns is not a stage that skipped its loop.

    The declaration is the only thing that lets the census tell the step's own
    hidden stream apart from a wide allocation no one asked for.
    """
    step_stream = _wide(cols=208)
    super_chunk_plan.declare_step_streams(step_stream)
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    lines = _census_lines(sc_lines)
    assert len(lines) == 1, lines
    assert "own=0" in lines[0], lines[0]
    assert "declared=1" in lines[0], lines[0]
    assert "|" not in lines[0], lines[0]
    assert step_stream.numel()


def test_an_undeclared_wide_stream_is_still_a_violation(sc_lines):
    """The control for the declaration: excusing has to be something said."""
    keep = _wide(cols=224)
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    lines = _census_lines(sc_lines)
    assert len(lines) == 1, lines
    assert "own=1" in lines[0], lines[0]
    assert "declared=0" in lines[0], lines[0]
    assert keep.numel()


def test_a_declaration_does_not_keep_a_step_alive(sc_lines):
    """A census entry must not be a reason for a step's rows to stay mapped."""
    import gc
    import weakref

    step_stream = _wide(cols=240)
    gone = weakref.ref(step_stream)
    super_chunk_plan.declare_step_streams(step_stream)
    del step_stream
    gc.collect()
    assert gone() is None
    keep = _wide(cols=224)
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    lines = _census_lines(sc_lines)
    assert lines and "declared=0" in lines[0], lines
    assert keep.numel()


@pytest.mark.parametrize("rel", MODEL_FILES)
def test_the_model_declares_the_streams_it_owns(rel: str):
    """A layer cannot name what it was never handed, so the model has to say it."""
    path = Path(__file__).resolve().parents[3] / rel
    tree = ast.parse(path.read_text(), filename=rel)
    calls = [
        ast.unparse(node.func).rsplit(".", 1)[-1]
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    ]
    assert "declare_step_streams" in calls, rel


def test_two_names_for_one_stream_are_declared_once(sc_lines):
    """`hidden_states = inputs_embeds` is one stream, not two excuses."""
    block = _wide(cols=256)
    super_chunk_plan.declare_step_streams(block, block)
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    lines = _census_lines(sc_lines)
    assert lines and "declared=1" in lines[0], lines
    assert block.numel()


def test_a_stream_that_outlived_its_step_is_not_declared(sc_lines):
    """A declaration describes one step, so a survivor stays an accusation.

    A wide block the last step left behind is the leak this instrument exists to
    find; carrying its declaration forward would excuse it at every later step.
    """
    leaked = _wide(cols=272)
    super_chunk_plan.declare_step_streams(leaked)
    current = _wide(cols=288)
    super_chunk_plan.declare_step_streams(current)
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    lines = _census_lines(sc_lines)
    assert len(lines) == 1, lines
    assert "declared=1" in lines[0], lines[0]
    assert f"{list(leaked.shape)}" in lines[0], lines[0]
    assert leaked.numel() and current.numel()
