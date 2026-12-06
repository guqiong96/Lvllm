# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The printed boot account must close, with no term solved for.

A KV figure computed as "budget minus everything else" hides a double count as a
negative KV, which is what made this account unreadable.  Parsing the printed
line back is the only check that says the two decompositions agree.
"""

import re

import pytest

from vllm.utils import vram_ledger

GIB = 1024**3
# The worker starts with the context already on the card, so a baseline of zero
# would let a resident term that forgot to subtract it pass.
BASELINE = GIB // 4

BOOT = re.compile(
    r"budget=(?P<budget>[\d.]+) \| weights=(?P<weights>[\d.]+) "
    r"torch_other=(?P<torch_other>[\d.]+) non_torch=(?P<non_torch>[\d.]+) "
    r"act_head=(?P<act_head>[\d.]+) graphs=(?P<graphs>[\d.]+)"
    r"(?:\s*\([^)]*\))? paid=(?P<paid>[\d.]+) => kv_rest=(?P<kv_rest>-?[\d.]+)"
)
CONSUMED = re.compile(
    r"consumed=(?P<consumed>[\d.]+) = weights=(?P<weights>[\d.]+) "
    r"\+ non_torch=(?P<non_torch>[\d.]+) \+ torch_other=(?P<torch_other>[\d.]+)"
)


def _numbers(line: str, pattern: re.Pattern) -> dict[str, float]:
    found = pattern.search(line)
    assert found is not None, f"the account line did not print: {line!r}"
    return {key: float(value) for key, value in found.groupdict().items()}


@pytest.fixture
def ledger_on(monkeypatch):
    monkeypatch.setenv("LK_VRAM_LEDGER", "1")
    for name in ("_seen", "_STEPS", "_PHASES", "_PHASE_STEPS"):
        monkeypatch.setattr(vram_ledger, name, type(getattr(vram_ledger, name))())
    # The owner walk is the expensive half of a real boot and says nothing here.
    monkeypatch.setattr(vram_ledger, "_owners_inner", lambda **kwargs: None)
    return vram_ledger


def _boot(ledger, monkeypatch, capsys, *, budget, total_consumed, weights, non_torch,
          headroom):
    ledger.boot(
        rank=0,
        total=16 * GIB,
        util=0.9,
        budget=budget,
        total_consumed=total_consumed,
        weights=weights,
        non_torch=non_torch,
        transient_headroom=headroom,
        cudagraphs=0,
        graphs_applied=False,
        kv=budget - total_consumed - headroom,
        tail=0,
        free_now=0,
        live_baseline=BASELINE,
        live_now=BASELINE + total_consumed - non_torch,
    )
    return capsys.readouterr().out


def test_boot_line_sums_to_its_own_budget(ledger_on, monkeypatch, capsys):
    """Every printed term, added up, is the printed budget: nothing is plugged."""
    out = _boot(
        ledger_on,
        monkeypatch,
        capsys,
        budget=14 * GIB,
        total_consumed=11 * GIB,
        weights=4 * GIB,
        non_torch=2 * GIB,
        headroom=GIB,
    )
    shown = _numbers(out, BOOT)
    totalled = (
        shown["weights"]
        + shown["torch_other"]
        + shown["non_torch"]
        + shown["act_head"]
        + shown["graphs"]
        + shown["kv_rest"]
    )
    assert abs(totalled - shown["budget"]) < 0.02
    assert shown["kv_rest"] > 0, "a healthy boot cannot offer a negative cache"


def test_budget_line_names_the_same_term_the_boot_line_does(ledger_on, monkeypatch,
                                                            capsys):
    """One expression, two print sites: the two lines must agree exactly."""
    total_consumed, weights, non_torch = 11 * GIB, 4 * GIB, 2 * GIB
    boot_out = _boot(
        ledger_on,
        monkeypatch,
        capsys,
        budget=14 * GIB,
        total_consumed=total_consumed,
        weights=weights,
        non_torch=non_torch,
        headroom=GIB,
    )
    capsys.readouterr()
    ledger_on.budget(
        rank=0,
        total_consumed=total_consumed,
        weights=weights,
        non_torch=non_torch,
        headroom=GIB,
        cudagraphs=0,
        kv=2 * GIB,
        requested=14 * GIB,
        live_baseline=0,
        live_now=weights + non_torch,
    )
    consumed = _numbers(capsys.readouterr().out, CONSUMED)
    assert abs(consumed["torch_other"] - _numbers(boot_out, BOOT)["torch_other"]) < 0.01
    assert consumed["torch_other"] == pytest.approx(
        (total_consumed - weights - non_torch) / GIB, abs=0.01
    )


def test_over_paid_budget_says_so_instead_of_a_negative_cache(ledger_on, monkeypatch,
                                                               capsys):
    """The refusal the reader needs: the terms, not a negative KV row."""
    out = _boot(
        ledger_on,
        monkeypatch,
        capsys,
        budget=5 * GIB,
        total_consumed=8 * GIB,
        weights=4 * GIB,
        non_torch=2 * GIB,
        headroom=GIB,
    )
    assert "exceed it by 4.00" in out, (
        "the refusal must name the shortfall, not only a negative KV row:\n" + out
    )


def test_torch_other_is_the_growth_beyond_weights(ledger_on):
    """The documented identity, asserted on positive numbers."""
    growth, weights, non_torch = 7 * GIB, 4 * GIB, 2 * GIB
    other = ledger_on.torch_other(growth + non_torch, weights, non_torch)
    assert other == growth - weights == 3 * GIB


OFF_BY = re.compile(r"resident measured=(?P<measured>[\d.]+) "
                    r"chained=(?P<chained>[\d.]+) off_by=(?P<off_by>-?[\d.]+)")


def test_chain_and_direct_reading_agree_when_inputs_are_consistent(
    ledger_on, monkeypatch, capsys
):
    """A consistent boot must show no gap between the two ways of counting."""
    out = _boot(
        ledger_on,
        monkeypatch,
        capsys,
        budget=14 * GIB,
        total_consumed=11 * GIB,
        weights=4 * GIB,
        non_torch=2 * GIB,
        headroom=GIB,
    )
    gap = OFF_BY.search(out)
    assert gap is not None, out
    assert float(gap["off_by"]) == pytest.approx(0.0, abs=0.01)


def test_a_chain_that_understates_residency_is_named_not_absorbed(
    ledger_on, monkeypatch, capsys
):
    """The 1 GiB the chain missed must appear as a named gap, not as KV."""
    ledger_on.boot(
        rank=0,
        total=16 * GIB,
        util=0.9,
        budget=14 * GIB,
        total_consumed=11 * GIB,
        weights=4 * GIB,
        non_torch=2 * GIB,
        transient_headroom=GIB,
        cudagraphs=0,
        graphs_applied=False,
        kv=2 * GIB,
        tail=0,
        free_now=0,
        live_baseline=BASELINE,
        live_now=BASELINE + 12 * GIB - 2 * GIB,
    )
    gap = OFF_BY.search(capsys.readouterr().out)
    assert gap is not None
    assert float(gap["off_by"]) == pytest.approx(1.0, abs=0.01)
