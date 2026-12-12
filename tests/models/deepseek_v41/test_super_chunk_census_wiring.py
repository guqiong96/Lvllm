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
import re
from pathlib import Path

import pytest
import torch

import vllm
from vllm.v1.worker.gpu import super_chunk_plan

VLLM_DIR = Path(vllm.__file__).parent

INNER = 1024
TOTAL = 4096
SITE = "model.layers.2.attn"
# The byte verdict needs a promise, and the census quotes the one the pool used.
PROMISE = 1 << 30  # 1 GiB, the dsv41 arm's declared peak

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
    monkeypatch.setattr(super_chunk_plan, "_BIGS_REPORTED", set())
    monkeypatch.setattr(super_chunk_plan, "_BAND_REPORTED", set())
    monkeypatch.setattr(super_chunk_plan, "_BAND_WIDEST", {})
    monkeypatch.setattr(super_chunk_plan, "_STEP_STREAMS", ())
    monkeypatch.setattr(super_chunk_plan, "_PROMISED_PEAK_BYTES", [])
    # The promise arrives the way it does in a worker process, through the setter
    # the KV budget calls: patching the reader would leave the real path untested.
    super_chunk_plan.set_promised_peak_bytes(PROMISE)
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
    "vllm/models/qwen4_exp/nvidia/model.py",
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


def test_a_block_only_a_running_frame_holds_is_reported_unheld(sc_lines):
    """Naming a frame's local would pin the block, so the line says what the heap knows.

    Reading frame locals returns a dict the frame keeps, and the block being
    counted would then outlive the step it was counted in. The control is the same
    kind of block filed in a dict, where the heap really does know the name.
    """
    survivor = _wide(cols=112)
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    lines = _census_lines(sc_lines)
    assert len(lines) == 1, lines
    assert "<unheld>" in lines[0], lines[0]
    assert f"{list(survivor.shape)}" in lines[0], lines[0]
    named = {"in_the_table": _wide(cols=113)}
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    assert "dict[in_the_table]" in _census_lines(sc_lines)[-1], _census_lines(sc_lines)[-1]


def test_the_census_scan_is_not_reported_as_a_holder(sc_lines):
    """The scan references every block, so it must never be the answer.

    Naming that list is what turned a per-layer verdict into hundreds of lines of
    indices, and it makes the instrument measure itself.
    """
    keep = {"keep": _wide(cols=128)}
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    lines = _census_lines(sc_lines)
    assert len(lines) == 1, lines
    table = lines[0].split(" | ", 1)[1]
    assert "dict[keep]" in table, table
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
    registry = {"blocks": block}
    named = super_chunk_plan._block_holders(block)
    assert "dict[blocks]" in named, named
    skipped = super_chunk_plan._block_holders(block, skip=(registry,))
    assert "blocks" not in skipped, skipped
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


def test_a_block_whose_rows_are_not_on_dim_zero_is_still_a_violation(sc_lines):
    """A packed batch axis is not a reason for a stage to skip its loop.

    Asking shape[0] reads such a table's batch length as its rows, so a stage
    holding the whole step's tokens one axis in stays invisible while violating
    the same invariant the report exists to catch.
    """
    keep = torch.zeros(1, TOTAL, 16, dtype=torch.bfloat16, device="cuda")
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    lines = _census_lines(sc_lines)
    assert len(lines) == 1, lines
    assert "own=1" in lines[0], lines[0]
    assert f"{list(keep.shape)}" in lines[0], lines[0]
    assert keep.numel()


def test_the_census_says_what_the_extra_rows_cost(sc_lines):
    """Rows rank nothing: the same rows cost bytes depending on the stride.

    A ledger comparing this line against a budget needs the bytes in the line,
    not a shape a reader has to multiply.
    """
    wide = _wide(rows=TOTAL, cols=1024)
    expected = wide.numel() * wide.element_size() >> 20
    assert expected > 0
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    lines = _census_lines(sc_lines)
    assert len(lines) == 1, lines
    assert f"extras={expected}MiB" in lines[0], lines[0]
    assert f"={expected}MiB+bfloat16" in lines[0], lines[0]
    assert wide.numel()


def test_a_legal_row_count_that_costs_more_than_the_promise_says_so(
    sc_lines, monkeypatch
):
    """The other half of the verdict: bytes, where every row count is legal.

    This is the shape of OOM a row census cannot see -- a table holding few rows
    of a large geometric size. It must be named by its cost against the promise
    the KV budget was sized with, or the step dies with the instrument silent.
    """
    super_chunk_plan.set_promised_peak_bytes(1 << 20)
    table = _wide(rows=INNER, cols=1024)
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    lines = _census_lines(sc_lines)
    assert any("rows are legal" in m for m in lines), lines
    assert any("2MiB" in m for m in lines), lines
    assert lines[0].startswith("[sc-census] first seen"), lines
    assert "own=0" in lines[0], lines[0]
    assert table.numel()


def test_a_costly_table_under_a_roomy_promise_stays_silent(sc_lines):
    """The control: the byte verdict is a comparison, not a list of allocations."""
    table = _wide(rows=INNER, cols=1024)
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    assert all("rows are legal" not in m for m in _census_lines(sc_lines)), sc_lines
    assert table.numel()


def test_the_census_quotes_the_promise_the_pool_was_sized_with():
    """One promise per engine: the census and the pool must not quote two.

    The worker that sized the headroom hands over the number it used, so a second
    derivation -- how a step gets two budgets and the ledger two explanations --
    has nowhere to appear.
    """
    worker = (VLLM_DIR / "v1" / "worker" / "gpu_worker.py").read_text()
    assert re.search(
        r"self\.declared_terms\s*=\s*vram_contract\.declared_terms\(", worker
    ), worker
    assert re.search(
        r"self\.declared_peak_bytes\s*=\s*sum\(\s*value for _, value in"
        r" self\.declared_terms\s*\)",
        worker,
    ), worker
    assert re.search(
        r"super_chunk_plan\.set_promised_peak_bytes\(self\.declared_peak_bytes\)",
        worker,
    ), worker


def test_nothing_in_the_instrument_asks_for_the_config_context():
    """A forward has no VllmConfig context, so asking there ends the step.

    This is the shape the boot of 2026-12-12 died in: a census line that quoted
    the promise called get_current_vllm_config(), which is set while a model is
    built and unset while a step runs. It cannot fail offline unless a test calls
    the instrument without a config, which is what a served step does.
    """
    source = Path(super_chunk_plan.__file__).read_text()
    assert "get_current_vllm_config" not in source, "the instrument asks for a context"
    runner = (VLLM_DIR / "v1" / "worker" / "gpu" / "model_runner.py").read_text()
    build = runner.split("def _build_super_chunk_plan")[1].split("\n    def ")[0]
    assert "get_current_vllm_config" not in build


def test_the_census_line_carries_the_promise_it_measured_against(sc_lines):
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    lines = _census_lines(sc_lines)
    assert len(lines) == 1, lines
    assert f"promise={PROMISE >> 20}MiB" in lines[0], lines[0]


def test_an_unrecorded_promise_is_said_as_none_and_verifies_nothing(sc_lines):
    """No promise must not read as a step that fits.

    Without the recorded number there is nothing to compare the live bytes to, so
    the line has to show the gap rather than a verdict of zero.
    """
    super_chunk_plan._PROMISED_PEAK_BYTES.clear()
    table = _wide(rows=INNER, cols=4096)
    super_chunk_plan.report_banding(TOTAL, SITE, ())
    lines = _census_lines(sc_lines)
    assert len(lines) == 1, lines
    assert "promise=none" in lines[0], lines[0]
    assert all("rows are legal" not in m for m in lines), lines
    assert table.numel()


def test_a_wider_step_than_any_this_site_said_is_said_again(sc_lines):
    """A verdict is not allowed to be used up by a shape nobody is measuring.

    The boot-time warmup is the narrowest step that will ever run. Once it has
    spent the line, a 32768-row step that also skipped banding is silent, and the
    log then reads as if banding had never been asked for at that width.
    """
    super_chunk_plan.band_bounds(None, 64, SITE)
    assert len(_band_lines(sc_lines)) == 1, _band_lines(sc_lines)
    super_chunk_plan.band_bounds(None, 64, SITE)
    assert len(_band_lines(sc_lines)) == 1, _band_lines(sc_lines)
    super_chunk_plan.band_bounds(None, 32768, SITE)
    lines = _band_lines(sc_lines)
    assert len(lines) == 2, lines
    assert "rows=32768" in lines[1], lines[1]
    assert "no plan" in lines[1], lines[1]
    # The record is the widest ever said, so a narrow step after it is silent.
    super_chunk_plan.band_bounds(None, 128, SITE)
    assert len(_band_lines(sc_lines)) == 2, _band_lines(sc_lines)
    # And a different verdict at a narrow width does not lower it: the wide step
    # is still the one nothing was measured with.
    super_chunk_plan.band_bounds(_Plan(128), 128, SITE)
    assert len(_band_lines(sc_lines)) == 3, _band_lines(sc_lines)
    super_chunk_plan.band_bounds(None, 4096, SITE)
    assert len(_band_lines(sc_lines)) == 3, _band_lines(sc_lines)


def test_a_banded_step_reports_the_width_it_was_banded_at(sc_lines):
    """The other half: a step that fits says so with the number it fit at."""
    plan = _Plan(4096)
    super_chunk_plan.band_bounds(plan, 4096, SITE)
    lines = _band_lines(sc_lines)
    assert len(lines) == 1, lines
    assert f"site={SITE}" in lines[0] and "rows=4096" in lines[0], lines[0]
    assert "bands=" in lines[0], lines[0]
    super_chunk_plan.band_bounds(_Plan(8192), 8192, SITE)
    lines = _band_lines(sc_lines)
    assert len(lines) == 2, lines
    assert "rows=8192" in lines[1], lines[1]
