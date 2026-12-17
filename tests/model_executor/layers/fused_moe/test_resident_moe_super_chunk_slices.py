# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resident MoE on a super-chunk-wide forward (no CUDA, no model).

A super-chunk step hands the MoE the whole SUB_M batch while the inner chunk
stays small. The modular kernel sizes its scratch from the batch it is given
(``modular_kernel.py``: ``M = a1.size(1)``), so one wide call allocates a
SUB_M-wide workspace on every MoE layer: measured 2026-11-11 on qwen3.6
2x5060Ti, four 288 MiB workspaces (32768 x topk 8 x moe_inter 576 x bf16) plus
hidden-sized scratch, 4.16 GiB of the 5.86 GiB profile peak.

``_run_resident_moe`` walks the batch in inner-sized slices instead. That is
only legal because a MoE layer is a per-token function, so the tests below
check both the bookkeeping and the assumption: the last one repeats with a
per-slice callable that *does* mix rows and requires the answers to differ,
otherwise "sliced equals one-shot" would prove nothing.
"""

import contextlib
import pytest
import torch

from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
    _run_resident_moe_impl,
)
from vllm.v1.worker.gpu import super_chunk_plan

INNER = 4
ROWS = 3 * INNER + 3  # 15: three full slices and a remainder


@pytest.fixture(autouse=True)
def _census_on(monkeypatch):
    monkeypatch.setattr("vllm.utils.lk_moe_env.super_chunk_census_enabled", lambda: True)


class Fake:
    """Only the attributes the helper reads."""

    class routed_experts:
        moe_batch_size = INNER
        layer_name = "model.layers.7.mlp.experts"


def run(runner, width=ROWS, mix_rows=False, ret=None):
    calls = []

    def run_fn(x, **kwargs):
        calls.append((x.shape[0], tuple(sorted(kwargs))))
        out = x * 2.0 if not mix_rows else x * 2.0 - x.float().mean(0, keepdim=True)
        return ret if ret is not None else out

    hidden = torch.arange(width, dtype=torch.float32).unsqueeze(1)
    betas = torch.arange(width, dtype=torch.float32).unsqueeze(1)  # per-row kwarg
    out = _run_resident_moe_impl(runner, run_fn, hidden, betas=betas)
    return out, calls, hidden


def test_wide_forward_is_walked_in_inner_slices():
    out, calls, hidden = run(Fake())
    assert calls == [(INNER, ("betas",))] * 3 + [(3, ("betas",))], calls
    assert torch.equal(out, hidden * 2.0)

    # Controls: exactly INNER rows, and fewer, must stay a single call.
    _, one, _ = run(Fake(), width=INNER)
    assert one == [(INNER, ("betas",))], one
    _, small, _ = run(Fake(), width=1)
    assert small == [(1, ("betas",))], small


def test_slicing_is_legal_only_because_the_layer_is_per_token():
    """The control test_wide_forward_is_walked_in_inner_slices needs."""
    mixed, calls, _ = run(Fake(), mix_rows=True)
    assert calls == [(INNER, ("betas",))] * 3 + [(3, ("betas",))], calls
    # A per-slice callable that mixes rows cannot reproduce the one-shot answer.
    x = torch.arange(ROWS, dtype=torch.float32).unsqueeze(1)
    one_shot = x * 2.0 - x.float().mean(0, keepdim=True)
    assert not torch.equal(mixed, one_shot)


def test_deferred_output_is_refused_instead_of_concatenated():
    try:
        run(Fake(), ret=object())
    except TypeError as exc:
        assert "deferred finalize" in str(exc), exc
    else:
        raise AssertionError("a non-tensor MoE output was concatenated")


@pytest.mark.parametrize("width,inner", [(15, 4), (9, 8), (5, 4), (7, 1)])
def test_a_row_round_is_byte_identical_to_one_call(width, inner):
    """The MoE's cut is a capacity cut: any width must give the same bits.

    The scan side of the plan is the opposite kind of cut, legal only on the
    kernel's own chunk grid. Row rounds are free exactly because nothing here
    recurses across rows, so the equivalence is the check that this layer has not
    grown a second recurrence -- and a one-row round is included because a tail
    slice is a band, not a batch of one.
    """

    class Runner:
        class routed_experts:
            moe_batch_size = inner
            layer_name = "model.layers.0.mlp.experts"

    hidden = (torch.arange(width * 4) % 17).view(width, 4).to(torch.bfloat16)
    seen = []

    def run_fn(x):
        seen.append(x.shape[0])
        return x * 3.0

    out = _run_resident_moe_impl(Runner(), run_fn, hidden)
    assert torch.equal(out, hidden * 3.0)
    assert sum(seen) == width and max(seen) <= inner, seen
    # The control: a callable that mixes rows must disagree, or the equivalence
    # above would be measuring nothing.
    mixed = _run_resident_moe_impl(
        Runner(), lambda x: x * 3.0 - x.float().mean(0, keepdim=True), hidden
    )
    assert not torch.equal(mixed, hidden.float() * 3.0 - hidden.float().mean(0, keepdim=True))


def test_the_walked_moe_holds_its_output_once():
    """Concatenating the rounds costs the step's rows twice -- twice over.

    This walk exists to stop a wide call sizing the layer's scratch from SUB_M
    rows; accumulating every round and joining it at the end would hand back a
    copy of the step's output on top of the rounds themselves.
    """
    import inspect

    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    source = inspect.getsource(moe_runner._run_resident_moe_impl)
    assert "write_step_output(stepped, part, lo)" in source
    assert "torch.cat(" not in source
    assert "outs.append" not in source

    class Runner:
        class routed_experts:
            moe_batch_size = 4
            layer_name = "model.layers.1.mlp.experts"

    hidden = torch.arange(11, dtype=torch.float32).unsqueeze(1)
    parts = []
    out = _run_resident_moe_impl(Runner(), lambda x: parts.append(x * 2.0) or x * 2.0, hidden)
    assert len(parts) == 3, parts
    assert torch.equal(out, hidden * 2.0)
    # The rounds were written into a buffer of the step's own, not borrowed.
    destinations = {part.untyped_storage().data_ptr() for part in parts}
    assert out.untyped_storage().data_ptr() not in destinations, destinations


@contextlib.contextmanager
def _sc_lines():
    """Messages the banding instrument emitted (its logger does not propagate)."""
    import logging

    from vllm.v1.worker.gpu import super_chunk_plan

    records: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = _Capture()
    super_chunk_plan.logger.addHandler(handler)
    level = super_chunk_plan.logger.level
    super_chunk_plan.logger.setLevel(logging.INFO)
    try:
        yield records
    finally:
        super_chunk_plan.logger.removeHandler(handler)
        super_chunk_plan.logger.setLevel(level)


def _fresh(monkeypatch):
    monkeypatch.setattr(super_chunk_plan, "_BAND_REPORTED", set())
    monkeypatch.setattr(super_chunk_plan, "_BAND_WIDEST", {})


def _band(records):
    return [m for m in records if "[sc-band]" in m]


def test_the_moe_site_says_the_rounds_it_walked(monkeypatch):
    """The layer's banding line does not describe this walk, so it says its own.

    Whether SUB_M rows reached the experts or stopped at an inner-wide slice is a
    fact about this site; reading it off another component's number is how the
    log came to say "bands=9" while the MoE ran the whole step.
    """
    _fresh(monkeypatch)
    with _sc_lines() as records:
        run(Fake())
    lines = _band(records)
    assert len(lines) == 1, lines
    assert "site=model.layers.7.mlp.experts" in lines[0], lines[0]
    assert f"rows={ROWS}" in lines[0], lines[0]
    assert "ROUNDS rounds=4 inner=4" in lines[0], lines[0]


def test_a_step_the_walk_already_fits_says_so_once(monkeypatch):
    """Bounded and not-bounded-yet must not look the same in the log."""
    _fresh(monkeypatch)
    with _sc_lines() as records:
        run(Fake(), width=INNER)
    lines = _band(records)
    assert len(lines) == 1 and "ONE PASS inner=4" in lines[0], lines
    with _sc_lines() as again:
        run(Fake(), width=INNER)
    assert _band(again) == [], again
    with _sc_lines() as records2:
        run(Fake(), width=4 * INNER + 3)
    lines = _band(records2)
    assert len(lines) == 1 and f"rows={4 * INNER + 3}" in lines[0], lines


def test_an_inner_of_zero_quotes_no_width(monkeypatch):
    """No inner is not an inner of zero: there is nothing to compare rows to."""
    _fresh(monkeypatch)

    class Runner:
        class routed_experts:
            moe_batch_size = 0
            layer_name = "model.layers.2.mlp.experts"

    with _sc_lines() as records:
        _run_resident_moe_impl(
            Runner(), lambda x: x * 2.0, torch.arange(9).unsqueeze(1).float()
        )
    assert _band(records) == [], _band(records)
