# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The boot account is one instant, and what it cannot name it says out loud.

Parsing the printed line back is the only check that the decomposition and the
budget agree.  A KV figure solved for by subtraction used to let the same bytes
count twice and print a negative cache, so nothing here accepts a derived term.
"""

import re

import pytest

from vllm.utils import vram_ledger

GIB = 1024**3
# The worker starts with the CUDA context on the card: a baseline of zero would
# let a term that forgot to subtract it pass.
BASELINE = GIB // 4

RESIDENT = re.compile(
    r"resident=(?P<resident>[\d.]+) = weights=(?P<weights>[\d.]+)"
    r" \+ torch_other=(?P<other>[\d.]+) \+ external=(?P<external>[\d.]+)"
    r" \+ undeclared=(?P<undeclared>-?[\d.]+)"
)
SPEND = re.compile(
    r"act_head=(?P<headroom>[\d.]+) graphs=(?P<graphs>[\d.]+)"
    r" paid=(?P<paid>[\d.]+) => kv=(?P<kv>-?[\d.]+)"
)
BUDGET = re.compile(r"budget=(?P<budget>[\d.]+)")


@pytest.fixture
def walks():
    """Which labels asked for a gc walk of the worker process."""
    return []


@pytest.fixture
def ledger_on(monkeypatch, walks):
    monkeypatch.setenv("LK_VRAM_LEDGER", "1")
    for name in ("_seen", "_STEPS", "_PHASES", "_PHASE_STEPS", "_declared"):
        monkeypatch.setattr(vram_ledger, name, type(getattr(vram_ledger, name))())
    monkeypatch.setattr(
        vram_ledger, "owners", lambda runner, **kw: walks.append(kw.get("label", ""))
    )
    return vram_ledger


def _boot(
    ledger,
    capsys,
    *,
    budget,
    resident,
    weights,
    external,
    headroom,
    growth_beyond_weights=0,
):
    """One boot, all inputs as the worker hands them over."""
    ledger.boot(
        rank=0,
        total=16 * GIB,
        util=0.9,
        budget=budget,
        resident=resident,
        weights=weights,
        external=external,
        transient_headroom=headroom,
        cudagraphs=0,
        tail=0,
        free_now=0,
        live_baseline=BASELINE,
        live_now=BASELINE + weights + growth_beyond_weights,
    )
    return capsys.readouterr().out


def _shown(out: str) -> dict[str, float]:
    found = RESIDENT.search(out) and SPEND.search(out) and BUDGET.search(out)
    assert found, f"the account did not print:\n{out}"
    terms: dict[str, float] = {}
    for pattern in (RESIDENT, SPEND, BUDGET):
        terms.update(
            {k: float(v) for k, v in pattern.search(out).groupdict().items()}
        )
    return terms


def test_the_decomposition_sums_to_resident_and_the_budget(ledger_on, capsys):
    out = _boot(
        ledger_on,
        capsys,
        budget=14 * GIB,
        resident=11 * GIB,
        weights=4 * GIB,
        external=3 * GIB,
        headroom=GIB,
        growth_beyond_weights=2 * GIB,
    )
    shown = _shown(out)
    assert (
        shown["weights"] + shown["other"] + shown["external"] + shown["undeclared"]
        == pytest.approx(shown["resident"], abs=0.02)
    )
    assert (
        shown["resident"] + shown["headroom"] + shown["graphs"] + shown["kv"]
        == pytest.approx(shown["budget"], abs=0.02)
    )


def test_a_term_the_engine_never_named_is_reported_not_hidden(ledger_on, walks, capsys):
    """2 GiB of allocator reservation is held memory, not a bigger KV budget."""
    out = _boot(
        ledger_on,
        capsys,
        budget=14 * GIB,
        resident=11 * GIB,
        weights=4 * GIB,
        external=3 * GIB,
        headroom=GIB,
        growth_beyond_weights=2 * GIB,
    )
    assert _shown(out)["undeclared"] == pytest.approx(2.0, abs=0.01)
    assert "on the card that no term names" in out
    assert walks, "an unknown this big must name its owner"


def test_a_small_unknown_does_not_cost_a_heap_walk(ledger_on, walks, capsys):
    out = _boot(
        ledger_on,
        capsys,
        budget=14 * GIB,
        resident=7 * GIB + 1024**2,
        weights=4 * GIB,
        external=3 * GIB + 1024**2,
        headroom=GIB,
    )
    assert _shown(out)["undeclared"] == pytest.approx(0.0, abs=0.01)
    assert not walks, "a healthy boot must not pay for a gc walk"


def test_an_overpaid_budget_states_the_shortfall(ledger_on, capsys):
    out = _boot(
        ledger_on,
        capsys,
        budget=5 * GIB,
        resident=8 * GIB,
        weights=4 * GIB,
        external=2 * GIB,
        headroom=GIB,
    )
    assert "exceed it by 4.00" in out


def test_torch_other_is_the_growth_beyond_weights(ledger_on):
    assert (
        vram_ledger.torch_other(BASELINE + 6 * GIB, BASELINE, 4 * GIB) == 2 * GIB
    )
