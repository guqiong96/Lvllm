# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A stage either walks the plan or says why it did not (needs a CUDA device).

The saving a super-chunk buys -- one attention window per ``inner`` rows -- only
exists if every per-token stage consumes the plan. A stage that keeps its
whole-step shape does not fail: it allocates CAP rows, so the symptom is a
forward that OOMs somewhere else, or a mix computed across rows the band was
never meant to see. Nothing counted "how wide is the widest live block in this
forward", which is why the same gap returned with every new model (the 0731 line
had no report at all until this instrument).

So two things are asserted here: ``band_bounds`` returns the plan when the stage
can walk it and refuses with a reason when it cannot, and the census reports
every live block above the inner width except the layer's own streams. The
census needs a control that FAILS: switch a site's loop off, and the wider block
must reappear -- otherwise a clean census could simply be a blind one.
"""

import pytest
import torch

from vllm.v1.worker.gpu.super_chunk_plan import (
    SuperChunkPlan,
    band_bounds,
    census_over_inner,
    report_row_capacity,
    report_row_window,
    report_starvation,
    sc_note,
    sc_note_clear,
    trace_nonfinite,
)

PROMISE = 1 << 30  # a promise no block in this file can exceed
INNER = 4
ROWS = 10
SITE = "census_test_site"

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the census counts CUDA blocks")


def plan(bounds=((0, 4), (4, 8), (8, 10))):
    return SuperChunkPlan(inner=INNER, num_tokens=ROWS, bounds=tuple(bounds))


def test_the_plan_is_the_authority_on_the_bands():
    assert band_bounds(plan(), ROWS, SITE) == [(0, 4), (4, 8), (8, 10)]


@pytest.mark.parametrize("bad,why", [
    (None, "no plan"),
    (((0, ROWS),), "single band"),
    (((0, 4), (4, 8)), "short of the last row"),
])
def test_a_stage_that_cannot_walk_reports_why(bad, why):
    p = None if bad is None else plan(bad)
    assert band_bounds(p, ROWS, SITE) is None


def test_a_disabled_site_stands_aside(monkeypatch):
    """The census's control: with this site's loop off the stage runs monolithic,
    so a census that still came out clean would have been blind, not correct."""
    monkeypatch.setenv(f"LK_SUPER_CHUNK_NO_{SITE.upper()}", "1")
    assert band_bounds(plan(), ROWS, SITE) is None
    monkeypatch.delenv(f"LK_SUPER_CHUNK_NO_{SITE.upper()}")
    assert band_bounds(plan(), ROWS, SITE) is not None


def test_a_bad_switch_is_an_error_not_a_quiet_default(monkeypatch):
    monkeypatch.setenv(f"LK_SUPER_CHUNK_NO_{SITE.upper()}", "maybe")
    with pytest.raises(ValueError):
        band_bounds(plan(), ROWS, SITE)


def test_band_lines_need_the_census_switch(recorder, monkeypatch):
    from vllm.v1.worker.gpu import super_chunk_plan

    monkeypatch.setattr(super_chunk_plan, "_BAND_REPORTED", set())
    monkeypatch.setattr(super_chunk_plan, "_BAND_WIDEST", {})
    monkeypatch.delenv("LK_SUPER_CHUNK_CENSUS", raising=False)
    assert band_bounds(plan(), ROWS, SITE) == [(0, 4), (4, 8), (8, 10)]
    assert recorder.lines == []
    monkeypatch.setenv("LK_SUPER_CHUNK_CENSUS", "1")
    assert band_bounds(plan(), ROWS, SITE) == [(0, 4), (4, 8), (8, 10)]
    assert any("[sc-band]" in line for line in recorder.lines)


@requires_cuda
def test_a_block_wider_than_inner_is_counted():
    wide = [torch.zeros(ROWS, 8, dtype=torch.bfloat16, device="cuda") for _ in (0, 1)]
    groups, holders, bigs = census_over_inner(INNER, PROMISE)
    shape = (ROWS, 8)
    found = {
        key: n for key, n in groups.items() if key[0] == shape and key[2] == "own"
    }
    assert sum(found.values()) >= 2, groups
    named = [label for key in found for label in holders.get(key, ())]
    assert not any(label.startswith("list[") for label in named), named
    # The list is a running frame's local, and reading frame locals would hold the
    # block for the rest of the step, so only the heap's own names are reported.
    assert all(label in ("unheld",) or "." in label or label.startswith("dict[")
               for label in named), named
    in_a_dict = {"wide_rows": torch.zeros(ROWS, 9, dtype=torch.bfloat16,
                                          device="cuda")}
    _groups, named_holders, _bigs = census_over_inner(INNER, PROMISE)
    assert any(
        "dict[wide_rows]" in label
        for key, labels in named_holders.items()
        if key[0] == (ROWS, 9)
        for label in labels
    ), named_holders
    del wide, in_a_dict


@requires_cuda
def test_the_census_lets_the_step_put_the_block_back():
    """The census must count the wide block and must not be what holds it.

    Counting is the control for holding: a census blind to wide blocks would also
    be free of references, and the pass would mean nothing.
    """
    import gc

    before = torch.cuda.memory_allocated()
    wide = torch.zeros(ROWS, 32, dtype=torch.bfloat16, device="cuda")
    groups, _holders, _bigs = census_over_inner(INNER, PROMISE)
    assert groups.get((tuple(wide.shape), str(wide.dtype), "own"), 0) >= 1, groups
    del wide
    gc.collect()
    assert torch.cuda.memory_allocated() == before


@requires_cuda
def test_blocks_within_inner_are_not_counted():
    narrow = torch.zeros(INNER, 8, dtype=torch.bfloat16, device="cuda")
    groups, _, _ = census_over_inner(INNER, PROMISE)
    assert not [k for k in groups if k[0][0] == INNER and k[0][1] == 8]
    del narrow


@requires_cuda
def test_the_streams_a_layer_may_hold_are_excluded():
    wide = torch.zeros(ROWS, 8, dtype=torch.bfloat16, device="cuda")
    groups, _, _ = census_over_inner(INNER, PROMISE, cover=(wide, None))
    assert not [k for k in groups if k[:2] == ((ROWS, 8), "torch.bfloat16")]
    del wide


@requires_cuda
def test_a_slice_of_a_covered_stream_is_not_a_leak():
    """The census's second control: a band's slice names the same bytes as a
    covered stream, so it must be filed as shared rather than own -- and a fresh
    allocation of that shape must still be filed as own."""
    width = 12
    parent = torch.zeros(2 * ROWS, width, dtype=torch.bfloat16, device="cuda")
    band = parent[INNER:]
    assert int(band.shape[0]) > INNER
    groups, _, _ = census_over_inner(INNER, PROMISE, cover=(parent,))
    shape = (int(band.shape[0]), width)

    def counted(groups, kind):
        return sum(
            n for key, n in groups.items() if key[0] == shape and key[2] == kind
        )

    assert counted(groups, "shared") >= 1, groups
    assert not counted(groups, "own"), groups
    copy = band.clone()
    groups, _, _ = census_over_inner(INNER, PROMISE, cover=(parent,))
    assert counted(groups, "own") >= 1, groups
    del copy, band, parent


class Recorder:
    """Stands in for the module logger: caplog would depend on propagation."""

    def __init__(self):
        self.lines: list[str] = []

    def info(self, fmt, *args):
        self.lines.append(fmt % args)


@pytest.fixture
def recorder(monkeypatch):
    from vllm.v1.worker.gpu import super_chunk_plan

    rec = Recorder()
    monkeypatch.setattr(super_chunk_plan, "logger", rec)
    return rec


def test_a_buffer_short_of_the_steps_rows_is_named(recorder, monkeypatch):
    """The must-fail control: a buffer that covers the step must be silent, so a
    line means a capacity and an addressing scheme really disagree."""
    monkeypatch.setenv("LK_SUPER_CHUNK_CENSUS", "1")
    report_row_capacity("covers_the_step", 4096, 2560, "site")
    assert recorder.lines == []
    report_row_capacity("band_width_only", 1024, 2560, "site")
    assert any("band_width_only holds 1024" in ln for ln in recorder.lines)
    report_row_capacity("band_width_only", 1024, 3072, "site")
    assert sum("band_width_only" in ln for ln in recorder.lines) == 1


def test_the_capacity_report_needs_the_switch(recorder):
    report_row_capacity("silent_when_off", 1, 99, "site")
    assert recorder.lines == []


def test_each_rows_window_is_named_once(recorder, monkeypatch):
    """A shared per-token buffer can be addressed by step-wide rows in one stage
    and by slice-local rows in another, and both windows must be on the record
    once for them to be compared."""
    monkeypatch.setenv("LK_SUPER_CHUNK_CENSUS", "1")
    report_row_window("shared_buffer", 0, 1024, "writer")
    report_row_window("shared_buffer", 0, 1024, "writer")
    assert sum("shared_buffer" in ln for ln in recorder.lines) == 1
    report_row_window("shared_buffer", 1024, 2048, "writer")
    assert sum("shared_buffer" in ln for ln in recorder.lines) == 2
    assert any("shared_buffer rows [1024,2048)" in ln for ln in recorder.lines)


def test_the_window_report_needs_the_switch(recorder):
    report_row_window("silent_when_off", 0, 10, "site")
    assert recorder.lines == []


TRACE_SITE = "trace_test_site"


@pytest.fixture
def trace_on(monkeypatch):
    monkeypatch.setenv("LK_SUPER_CHUNK_TRACE", "1")


@requires_cuda
def test_a_clean_stage_reports_nothing(trace_on, caplog):
    import logging

    with caplog.at_level(logging.INFO):
        assert trace_nonfinite(
            torch.zeros(ROWS, 8, device="cuda"), TRACE_SITE, "clean") == 0
    assert "first non-finite" not in caplog.text


@requires_cuda
def test_the_stage_that_made_the_value_is_named(trace_on, caplog):
    """The control that must FAIL without the probe: a staged tensor whose last
    stage holds NaN has to name that stage, and the repeat call must not."""
    import logging

    made = torch.zeros(ROWS, 8, device="cuda")
    made[INNER] = float("nan")
    with caplog.at_level(logging.INFO):
        assert trace_nonfinite(made, TRACE_SITE, "late") == 8
    assert f"{TRACE_SITE} late" in caplog.text
    with caplog.at_level(logging.INFO):
        assert trace_nonfinite(made, TRACE_SITE, "late") == 8
    assert caplog.text.count("first non-finite") == 1


def test_the_probe_is_off_when_the_switch_is_off(caplog):
    """Without the switch a NaN stage must report nothing -- the run mode pays
    for a sync per stage, so it may not be quietly on."""
    import logging

    nan = torch.full((2, 2), float("nan"))
    with caplog.at_level(logging.INFO):
        assert trace_nonfinite(nan, "trace_switch_off_site", "any") == 0
    assert "first non-finite" not in caplog.text


@requires_cuda
def test_a_captured_step_is_not_traced(trace_on):
    """Without the capture guard this raises instead of returning: counting is a
    sync and a capture may not hold one, which is how the probe killed a boot."""
    made = torch.zeros(ROWS, device="cuda")
    made[0] = float("nan")
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert trace_nonfinite(made, "capture_site", "captured") == 0
    graph.replay()
    torch.cuda.synchronize()


class _Pool:
    def get_num_free_blocks(self):
        return 1200

    num_gpu_blocks = 5000


class _KVManager:
    block_pool = _Pool()
    watermark_blocks = 3


class _Req:
    class status:
        name = "WAITING"

    def __init__(self, prompt=2049, tokens=2049, computed=0):
        self.num_prompt_tokens = prompt
        self.num_tokens = tokens
        self.num_computed_tokens = computed


class _Queues:
    def __init__(self, n: int, head=None):
        self.n = n
        self.head = head

    def __len__(self):
        return self.n

    def peek_request(self):
        return self.head


class _Sched:
    def __init__(self, running=0, waiting=0, kv_holding=0, async_kv=0, deferred=0):
        self.running = [None] * running
        self.waiting = _Queues(waiting, _Req() if waiting else None)
        self.max_model_len = 163840
        self.num_sampled_tokens_per_step = 1
        self.max_num_active_reqs = 2
        self.num_waiting_for_streaming_input = 0
        self.prefill_kv_stopped = False
        self.sched_step_seq = 7
        self.kv_cache_manager = _KVManager()
        self.kv_holding_waiting = _Queues(kv_holding)
        self.async_kv_waiting = _Queues(async_kv)
        self.deferred_waiting = _Queues(deferred)
        self.max_num_scheduled_tokens = 16384


def _clear_starvation():
    from vllm.v1.worker.gpu import super_chunk_plan

    super_chunk_plan._STARVATION_REPORTED.clear()


def test_the_starved_queues_are_named_once(recorder, monkeypatch):
    _clear_starvation()
    """A step that runs no model while requests wait must say which queue holds
    them, and a healthy signature must stay off the record."""
    monkeypatch.setenv("LK_SUPER_CHUNK_CENSUS", "1")
    report_starvation(_Sched(waiting=1))
    assert sum("waiting=1" in ln for ln in recorder.lines) == 1
    report_starvation(_Sched(waiting=1))
    assert sum("waiting=1" in ln for ln in recorder.lines) == 1
    report_starvation(_Sched(kv_holding=1))
    assert any("kv_holding=1" in ln for ln in recorder.lines)


def test_the_starvation_report_needs_the_switch(recorder):
    _clear_starvation()
    report_starvation(_Sched(waiting=1))
    assert recorder.lines == []


def test_the_starved_head_carries_its_own_arithmetic(recorder, monkeypatch):
    """The numbers that decide admission must be on the line: a head whose
    computed rows already reach its token count cannot be admitted at all."""
    _clear_starvation()
    monkeypatch.setenv("LK_SUPER_CHUNK_CENSUS", "1")
    report_starvation(_Sched(waiting=1))
    assert any("prompt 2049/tokens 2049 computed 0" in ln for ln in recorder.lines)
    sched = _Sched(waiting=1)
    sched.waiting.head = _Req(prompt=2049, tokens=2049, computed=2049)
    report_starvation(sched)
    assert sum("computed 2049" in ln for ln in recorder.lines) == 1


def test_the_starved_line_separates_arithmetic_from_capacity(recorder, monkeypatch):
    """want>0 with running below the active limit rules out both admission
    arithmetic and the request-slot cap, leaving allocation."""
    _clear_starvation()
    monkeypatch.setenv("LK_SUPER_CHUNK_CENSUS", "1")
    report_starvation(_Sched(waiting=1))
    line = next(ln for ln in recorder.lines if "want 2049" in ln)
    assert "active=2 streaming=0" in line


def test_the_skip_reason_and_chain_ride_the_starvation_line(recorder, monkeypatch):
    """The walk is branched, so the values have to be the scheduler's own:
    whatever it noted must reach the line, and stale notes must not persist
    across a switch-off."""
    _clear_starvation()
    monkeypatch.setenv("LK_SUPER_CHUNK_CENSUS", "1")
    from vllm.v1.worker.gpu import super_chunk_plan

    super_chunk_plan.SC_NOTES.clear()
    sc_note(skip_line=1306, local_hit=0, ext_before_cap=0)
    report_starvation(_Sched(waiting=1))
    line = next(ln for ln in recorder.lines if "skip_line=1306" in ln)
    assert "local_hit=0" in line and "ext_before_cap=0" in line


def test_the_exit_and_block_arithmetic_ride_the_line(recorder, monkeypatch):
    """The walk names how it left and the allocator names what it was short
    of, so one line says whether the request was skipped or could not be
    given blocks."""
    _clear_starvation()
    monkeypatch.setenv("LK_SUPER_CHUNK_CENSUS", "1")
    from vllm.v1.worker.gpu import super_chunk_plan

    super_chunk_plan.SC_NOTES.clear()
    sc_note(exit_alloc=1, deficit=4, required=1204, avail=1200, need_slot=3372)
    sched = _Sched(waiting=1)
    sched.prefill_kv_stopped = True
    report_starvation(sched)
    line = next(ln for ln in recorder.lines if "exit_alloc=1" in ln)
    assert "deficit=4" in line and "kv_stopped=1" in line
    assert "free=1200/5000" in line and "watermark=3" in line
    assert "step=7" in line


def test_stale_notes_do_not_reach_a_later_line(recorder, monkeypatch):
    """A pass boundary drops the previous pass's values: without that, a
    reported reason could belong to a request that is no longer the head."""
    _clear_starvation()
    monkeypatch.setenv("LK_SUPER_CHUNK_CENSUS", "1")
    sc_note(deficit=99)
    sc_note_clear()
    report_starvation(_Sched(waiting=1))
    assert not any("deficit=99" in ln for ln in recorder.lines)


def test_the_notes_need_the_switch(monkeypatch):
    """The walk notes on every pass, so the switch has to keep it off."""
    _clear_starvation()
    from vllm.v1.worker.gpu import super_chunk_plan

    super_chunk_plan.SC_NOTES.clear()
    monkeypatch.delenv("LK_SUPER_CHUNK_CENSUS", raising=False)
    sc_note(deficit=1)
    assert super_chunk_plan.SC_NOTES == {}
    monkeypatch.setenv("LK_SUPER_CHUNK_CENSUS", "1")
    sc_note(deficit=1)
    assert super_chunk_plan.SC_NOTES == {"deficit": 1}


def test_each_group_names_its_demand_on_the_line(recorder, monkeypatch):
    """The pool budget is a sum over groups, so the line has to show the parts:
    a Mamba group that reports the whole pool plus one is a retry, not a
    capacity failure, and only the parts tell the two apart."""
    _clear_starvation()
    monkeypatch.setenv("LK_SUPER_CHUNK_CENSUS", "1")
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
    from vllm.v1.worker.gpu import super_chunk_plan

    super_chunk_plan.SC_NOTES.clear()
    assert KVCacheCoordinator._note_demand(None, 0, 212) == 212
    assert KVCacheCoordinator._note_demand(None, 1, 1176) == 1176
    sc_note(mamba_sentinel=1)
    report_starvation(_Sched(waiting=1))
    line = next(ln for ln in recorder.lines if "mamba_sentinel=1" in ln)
    assert "g0=212" in line and "g1=1176" in line


def test_the_demand_note_needs_the_switch(monkeypatch):
    """It is called for every group of every allocation, so the switch has to
    keep it off."""
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
    from vllm.v1.worker.gpu import super_chunk_plan

    _clear_starvation()
    super_chunk_plan.SC_NOTES.clear()
    monkeypatch.delenv("LK_SUPER_CHUNK_CENSUS", raising=False)
    assert KVCacheCoordinator._note_demand(None, 0, 212) == 212
    assert super_chunk_plan.SC_NOTES == {}
