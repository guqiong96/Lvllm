# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The boot account is one instant, and what it cannot name it says out loud.

Parsing the printed line back is the only check that the decomposition and the
budget agree.  A KV figure solved for by subtraction used to let the same bytes
count twice and print a negative cache, so nothing here accepts a derived term.
"""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm.utils import vram_contract, vram_ledger

GIB = 1024**3
MIB = 1024**2
# The worker starts with the CUDA context on the card: a baseline of zero would
# let a term that forgot to subtract it pass.
BASELINE = GIB // 4

RESIDENT = re.compile(
    r"resident=(?P<resident>[\d.]+) = weights=(?P<weights>[\d.]+)"
    r" \+ torch_other=(?P<other>[\d.]+)"
    r" \+ allocator_cached=(?P<cached>[\d.]+)"
    r" \+ external=(?P<external>[\d.]+)"
    r" \+ undeclared=(?P<undeclared>-?[\d.]+)"
)
COUNTERS = re.compile(
    r"allocator retried (?P<retries>\d+) allocations"
    r" and recovered from (?P<ooms>\d+) out-of-memory"
)
SPEND = re.compile(
    r"headroom=(?P<headroom>[\d.]+) \(observed=(?P<observed>[\d.]+)"
    r" card=(?P<card>[\d.]+) declared=(?P<declared>[\d.]+)\)"
    r" graphs=(?P<graphs>[\d.]+) paid=(?P<paid>[\d.]+)"
    r" => kv_mapped=(?P<kv>-?[\d.]+)"
)
BUDGET = re.compile(r"budget=(?P<budget>[\d.]+)")
GAP = re.compile(
    r"a step peaked ([\d.]+) and the declarations name ([\d.]+):"
    r" ([\d.]+) of a step is charged"
)


def _config(*, length=262144, reqs=2, backend="auto", dcp=1):
    """A config carrying only what the contract reads, and nothing else."""
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=length),
        scheduler_config=SimpleNamespace(max_num_seqs=reqs),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
        kernel_config=SimpleNamespace(sparse_indexer_topk_backend=backend),
    )


@pytest.fixture
def walks():
    """Which labels asked for a gc walk of the worker process."""
    return []


@pytest.fixture
def ledger_on(monkeypatch, walks):
    monkeypatch.setenv("LK_VRAM_LEDGER", "1")
    for name in (
        "_seen",
        "_STEPS",
        "_PHASES",
        "_PHASE_STEPS",
        "_declared",
        "_CARD_PEAK_BYTES",
    ):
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
    declared=None,
    card_peak=None,
    growth_beyond_weights=0,
    declared_terms=None,
    cached=0,
    retries=0,
    ooms=0,
):
    """One boot, with headroom combined the way the worker combines it."""
    promised = GIB if declared is None else declared
    card = headroom if card_peak is None else card_peak
    ledger.boot(
        rank=0,
        total=16 * GIB,
        util=0.9,
        budget=budget,
        resident=resident,
        weights=weights,
        external=external,
        allocator_cached=cached,
        alloc_retries=retries,
        ooms=ooms,
        transient_headroom=max(headroom, card, promised),
        observed_headroom=headroom,
        card_peak_bytes=card,
        declared_headroom=promised,
        declared_terms=declared_terms if declared_terms is not None else (),
        cudagraphs=0,
        tail=0,
        free_now=0,
        live_baseline=BASELINE,
        live_now=BASELINE + weights + growth_beyond_weights,
    )
    return capsys.readouterr().out


def _shown(out: str) -> dict[str, float]:
    assert (
        RESIDENT.search(out) and SPEND.search(out) and BUDGET.search(out)
        and COUNTERS.search(out)
    ), out
    terms: dict[str, float] = {}
    for pattern in (RESIDENT, SPEND, BUDGET, COUNTERS):
        terms.update({k: float(v) for k, v in pattern.search(out).groupdict().items()})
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
        shown["weights"]
        + shown["other"]
        + shown["cached"]
        + shown["external"]
        + shown["undeclared"]
        == pytest.approx(shown["resident"], abs=0.02)
    )
    assert (
        shown["resident"] + shown["headroom"] + shown["graphs"] + shown["kv"]
        == pytest.approx(shown["budget"], abs=0.02)
    )


def test_a_term_the_engine_never_named_is_reported_not_hidden(ledger_on, walks, capsys):
    """2 GiB the counters explain neither way is held memory, not more KV."""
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


def test_the_allocator_cache_is_its_own_term_not_the_unknown(ledger_on, walks, capsys):
    """Segments torch holds for reuse are named; the leftover stays empty.

    Charging them to the leftover would call reuse "held memory" on every healthy
    boot and still leave no line for bytes nothing explains.
    """
    out = _boot(
        ledger_on,
        capsys,
        budget=14 * GIB,
        resident=13 * GIB,
        weights=4 * GIB,
        external=3 * GIB,
        headroom=GIB,
        growth_beyond_weights=3 * GIB,
        cached=3 * GIB,
    )
    shown = _shown(out)
    assert shown["cached"] == pytest.approx(3.0, abs=0.01)
    assert shown["undeclared"] == pytest.approx(0.0, abs=0.01)
    assert "no term names" not in out
    assert not walks, "reuse is not an unknown; it must not cost a gc walk"


def test_a_boot_that_never_retried_says_zero(ledger_on, capsys):
    out = _boot(
        ledger_on,
        capsys,
        budget=14 * GIB,
        resident=8 * GIB,
        weights=4 * GIB,
        external=4 * GIB,
        headroom=GIB,
    )
    assert (_shown(out)["retries"], _shown(out)["ooms"]) == (0.0, 0.0)


def test_a_fuller_budget_shows_up_as_retries_not_as_a_smaller_cache(
    ledger_on, capsys
):
    """An allocator that had to retry is the budget being full; say the count."""
    out = _boot(
        ledger_on,
        capsys,
        budget=14 * GIB,
        resident=8 * GIB,
        weights=4 * GIB,
        external=4 * GIB,
        headroom=GIB,
        retries=3,
        ooms=1,
    )
    assert (_shown(out)["retries"], _shown(out)["ooms"]) == (3.0, 1.0)


def test_the_counters_are_the_window_and_not_the_process_total(capsys):
    """A diff of two snapshots reports what this boot did, not all-time totals."""
    from vllm.utils.mem_utils import MemorySnapshot

    device = torch.device("cpu")
    late = MemorySnapshot(
        device=device,
        auto_measure=False,
        torch_allocated=6 * GIB,
        torch_memory=9 * GIB,
        alloc_retries=5,
        ooms=2,
    )
    early = MemorySnapshot(
        device=device,
        auto_measure=False,
        torch_allocated=2 * GIB,
        torch_memory=2 * GIB,
        alloc_retries=2,
        ooms=1,
    )
    window = late - early
    # (9-6) - (2-2): the segments this window took and kept, not what torch holds.
    assert window.allocator_cached == 3 * GIB
    assert (window.alloc_retries, window.ooms) == (3, 1)


def test_a_small_unknown_does_not_cost_a_heap_walk(ledger_on, walks, capsys):
    out = _boot(
        ledger_on,
        capsys,
        budget=14 * GIB,
        resident=7 * GIB + MIB,
        weights=4 * GIB,
        external=3 * GIB + MIB,
        headroom=GIB,
    )
    assert _shown(out)["undeclared"] == pytest.approx(0.0, abs=0.01)
    assert not walks, "a healthy boot must not pay for a gc walk"


def test_a_declaration_larger_than_the_step_costs_kv_exactly(ledger_on, capsys):
    """A context-scaled promise the step never showed must come out of KV whole."""
    seen = _boot(
        ledger_on,
        capsys,
        budget=14 * GIB,
        resident=8 * GIB,
        weights=4 * GIB,
        external=3 * GIB + MIB,
        headroom=GIB,
    )
    capsys.readouterr()
    promised = _boot(
        ledger_on,
        capsys,
        budget=14 * GIB,
        resident=8 * GIB,
        weights=4 * GIB,
        external=3 * GIB + MIB,
        headroom=GIB,
        declared=4 * GIB,
    )
    before, after = _shown(seen)["kv"], _shown(promised)["kv"]
    assert _shown(promised)["headroom"] == pytest.approx(4.0, abs=0.01)
    assert before - after == pytest.approx(3.0, abs=0.01)


def test_a_step_that_peaks_above_the_declarations_names_the_gap(
    ledger_on, capsys, walks
):
    """The gap is a term of the account: paid for, and said out loud by size."""
    out = _boot(
        ledger_on,
        capsys,
        budget=14 * GIB,
        resident=8 * GIB,
        weights=4 * GIB,
        external=4 * GIB,
        headroom=3 * GIB,
        declared=GIB,
    )
    peaked, named, gap = (float(v) for v in GAP.search(out).groups())
    assert (peaked, named, gap) == (3.0, 1.0, 2.0)
    assert walks == ["unnamed-step-peak:0"], "the gap must name who holds it"


def test_the_two_kv_figures_say_which_one_they_are(ledger_on, capsys):
    """Two numbers both called KV is how one gets read as the other.

    The boot prints the MAPPED ceiling the budget spares; the pool prints what
    may be COMMITTED, which is the smaller figure the advertised length obeys.
    """
    out = _boot(
        ledger_on,
        capsys,
        budget=14 * GIB,
        resident=8 * GIB,
        weights=4 * GIB,
        external=4 * GIB,
        headroom=GIB,
    )
    assert "=> kv_mapped=" in out, out
    pool = (
        Path(vram_ledger.__file__).parents[1]
        / "v1"
        / "worker"
        / "extensible_kv_cache.py"
    ).read_text()
    assert "submittable=%s" in pool, "the pool's committed ceiling must name itself"
    assert "reserve_growth=%s available=" not in pool, (
        "an unlabelled available= is a third figure for one quantity"
    )


def test_a_boot_that_declared_every_term_says_nothing_extra(
    ledger_on, capsys, walks
):
    """The healthy case stays silent: a step the declarations already cover."""
    out = _boot(
        ledger_on,
        capsys,
        budget=14 * GIB,
        resident=8 * GIB,
        weights=4 * GIB,
        external=4 * GIB,
        headroom=GIB,
        declared=3 * GIB,
    )
    assert not GAP.search(out)
    assert not walks, "a fully declared step must not pay for a gc walk"


def test_the_promise_prints_the_terms_it_is_summed_from(ledger_on, capsys):
    """A promise nobody can decompose can be quietly too big and look healthy."""
    out = _boot(
        ledger_on,
        capsys,
        budget=14 * GIB,
        resident=8 * GIB,
        weights=4 * GIB,
        external=4 * GIB,
        headroom=GIB,
        declared=2 * GIB,
        declared_terms=(("held:32768x10240", 3 * GIB // 2), ("indexer_logits", GIB // 2)),
    )
    assert "declared = held:32768x10240 1.50 + indexer_logits 0.50" in out


def test_a_promise_that_disagrees_with_its_own_terms_is_a_bug(ledger_on, capsys):
    with pytest.raises(AssertionError):
        _boot(
            ledger_on,
            capsys,
            budget=14 * GIB,
            resident=8 * GIB,
            weights=4 * GIB,
            external=4 * GIB,
            headroom=GIB,
            declared=3 * GIB,
            declared_terms=(("held:32768x10240", GIB), ("indexer_logits", GIB)),
        )


def test_headroom_below_the_terms_it_takes_the_larger_of_is_a_bug(ledger_on, capsys):
    with pytest.raises(AssertionError):
        ledger_on.boot(
            rank=0,
            total=16 * GIB,
            util=0.9,
            budget=14 * GIB,
            resident=8 * GIB,
            weights=4 * GIB,
            external=3 * GIB + MIB,
            allocator_cached=0,
            alloc_retries=0,
            ooms=0,
            transient_headroom=GIB,
            observed_headroom=GIB,
            card_peak_bytes=GIB,
            declared_headroom=6 * GIB,
            cudagraphs=0,
            tail=0,
            free_now=0,
            live_baseline=BASELINE,
            live_now=BASELINE + 4 * GIB,
        )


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
    assert vram_ledger.torch_other(BASELINE + 6 * GIB, BASELINE, 4 * GIB) == 2 * GIB


def test_a_longer_context_never_asks_for_less_headroom(monkeypatch):
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "512")
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB", "2048")
    sizes = [
        vram_contract.declared_peak_bytes(
            _config(length=length, reqs=512), step_streams=0
        )
        for length in (1024, 32768, 262144, 1048576)
    ]
    assert sizes == sorted(sizes)
    assert sizes[0] == 512 * MIB * 2, "the prefill budget is the floor"
    assert sizes[-1] == 2048 * MIB * 2, "the decode budget is the ceiling"
    # Two requests at a long context never fill the decode budget: rows bound it.
    assert vram_contract.declared_peak_bytes(
        _config(length=1048576, reqs=2), step_streams=0
    ) == 512 * MIB * 2


def test_the_fp32_read_is_the_only_reason_for_a_second_buffer(monkeypatch):
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "512")
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB", "2048")
    double = vram_contract.declared_peak_bytes(
        _config(length=262144, backend="auto"), step_streams=0
    )
    single = vram_contract.declared_peak_bytes(
        _config(length=262144, backend="deep_select", dcp=1), step_streams=0
    )
    assert double == 2 * single


def test_the_contract_reads_the_budgets_the_kernels_enforce(monkeypatch):
    """Setting the kernels' own budgets must move the contract, or it is a guess."""
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "128")
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB", "256")
    shown = vram_contract.declared_peak_bytes(
        _config(length=1024, reqs=2), step_streams=0
    )
    assert shown == 128 * MIB * 2


def test_headroom_is_the_larger_of_the_step_and_the_promise(monkeypatch):
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "512")
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB", "2048")
    config = _config(length=262144)
    promised = vram_contract.declared_peak_bytes(config, step_streams=0)
    assert vram_contract.headroom_bytes(4 * promised, promised) == 4 * promised
    assert vram_contract.headroom_bytes(promised // 4, promised) == promised


def test_streams_and_logits_a_step_holds_at_once_are_added(monkeypatch):
    """The step's rows and the indexer's logits are alive together, so both cost.

    Comparing them let a step that holds both spend the smaller term twice.
    """
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "512")
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB", "2048")
    logits = vram_contract.declared_peak_bytes(_config(), step_streams=0)
    both = vram_contract.declared_peak_bytes(_config(), step_streams=MIB)
    assert both - logits == MIB, "the promise took the larger family instead of both"
    twice = vram_contract.declared_peak_bytes(_config(), step_streams=2 * MIB)
    assert twice - both == MIB, "a stream that arrives later must cost its own bytes"


def test_the_suggestion_and_the_allocation_quote_the_same_sum():
    """A suggested --kv-cache-memory the engine cannot reach is a false promise."""
    from vllm.v1.worker.gpu_worker import suggested_kv_cache_bytes

    to_gpu, to_requested = suggested_kv_cache_bytes(
        free_memory=15 * GIB,
        requested_memory=14 * GIB,
        consumed=8 * GIB,
        headroom=2 * GIB,
        cudagraphs=GIB,
    )
    assert to_requested == 14 * GIB - 8 * GIB - 2 * GIB - GIB
    assert to_gpu - to_requested == GIB, "only the budget differs between them"
    doubled = suggested_kv_cache_bytes(
        free_memory=15 * GIB,
        requested_memory=14 * GIB,
        consumed=8 * GIB,
        headroom=2 * GIB,
        cudagraphs=2 * GIB,
    )
    assert to_requested - doubled[1] == GIB, "graphs must be counted exactly once"


def _phase(ledger, monkeypatch, capsys, before, after):
    monkeypatch.setattr(vram_ledger, "_live", iter((before, after)).__next__)
    ledger.phase_begin("create")
    ledger.phase_end("create")
    return capsys.readouterr().out


def test_a_phase_that_only_grew_torch_reports_nothing_extra(ledger_on, monkeypatch, capsys):
    # allocated, reserved, peak, free
    out = _phase(ledger_on, monkeypatch, capsys, (1.0, 1.0, 1.0, 9.0), (3.0, 3.0, 3.0, 7.0))
    assert "torch=2.00" in out
    assert "card=2.00" in out, out
    assert "outside_torch=0.00" in out


def test_a_phase_losing_card_memory_torch_never_held_is_named(ledger_on, monkeypatch, capsys):
    out = _phase(ledger_on, monkeypatch, capsys, (1.0, 1.0, 1.0, 9.0), (2.0, 2.0, 2.0, 6.0))
    assert "torch=1.00" in out
    assert "card=3.00" in out
    assert "outside_torch=2.00" in out


def test_torchs_reserved_growth_is_not_a_step_peak(ledger_on, monkeypatch, capsys):
    """Segment cache that empty_cache reclaims is torch's, not the KV account's."""
    monkeypatch.setattr(
        vram_ledger,
        "_live",
        iter([(1.0, 1.0, 1.0, 9.0), (1.0, 3.5, 2.5, 6.5)]).__next__,
    )
    ledger_on.phase_begin("profile:forward")
    ledger_on.phase_end("profile:forward")
    assert vram_ledger.step_peak_bytes() == 0


def _measure(**kw):
    """measure_kv_cache_bytes with one card's shape; only the kw differ."""
    from vllm.v1.worker.extensible_kv_cache import measure_kv_cache_bytes

    base = dict(
        init_free_memory=16 * GIB,
        free_memory=8 * GIB,
        committed_bytes=0,
        requested_memory=14 * GIB,
    )
    base.update(kw)
    return measure_kv_cache_bytes(**base)


def test_the_margin_is_a_floor_because_the_step_is_measured():
    """A repeating outside-torch step lives in headroom, not in the margin."""
    still = _measure(transient_peak_bytes=2 * GIB)
    assert still == int(4 * GIB), "min(14-8, 8-1) - 2"
    grown = _measure(transient_peak_bytes=2 * GIB, non_torch_growth_bytes=5 * GIB)
    assert grown == still, "one-time pool mapping must not cost KV twice"


def test_the_measured_boot_accounts_reproduce_under_the_margin():
    from vllm.v1.worker.extensible_kv_cache import measure_kv_cache_bytes

    # gemma4's real boot committed exactly this; 0.60 keeps the floor ruling.
    gemma = measure_kv_cache_bytes(
        init_free_memory=round(14.86 * GIB),
        free_memory=round(4.28 * GIB),
        committed_bytes=round(0.01 * GIB),
        requested_memory=round(13.96 * GIB),
        transient_peak_bytes=round(1.30 * GIB),
        torch_reserve_growth_bytes=round(0.52 * GIB),
        non_torch_growth_bytes=round(5.61 * GIB),
    )
    assert gemma == pytest.approx(round(1.99 * GIB), abs=2 * MIB)
    # 0731: the budget tail cannot pay its 16384-row peak. That boot is not a
    # smaller KV cache any more; the step's charge is named where it fails.
    with pytest.raises(ValueError, match="Nothing is left for the KV cache") as starved:
        measure_kv_cache_bytes(
            init_free_memory=round(15.02 * GIB),
            free_memory=round(3.50 * GIB),
            committed_bytes=round(0.01 * GIB),
            requested_memory=round(14.74 * GIB),
            transient_peak_bytes=round(4.64 * GIB),
            torch_reserve_growth_bytes=0,
            non_torch_growth_bytes=round(3.43 * GIB),
        )
    assert "charged 4.64 GiB" in str(starved.value), str(starved.value)


def test_the_card_peak_joins_the_headroom_max(monkeypatch):
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "512")
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB", "2048")
    declared = vram_contract.declared_peak_bytes(_config(length=1024), step_streams=0)
    assert vram_contract.headroom_bytes(GIB, declared, 4 * GIB) == 4 * GIB
    assert vram_contract.headroom_bytes(6 * GIB, declared, 4 * GIB) == 6 * GIB


def test_only_windowed_phases_record_the_card_peak(ledger_on, monkeypatch):
    def run(label, before, after):
        monkeypatch.setattr(vram_ledger, "_live", iter((before, after)).__next__)
        ledger_on.phase_begin(label)
        ledger_on.phase_end(label)

    #            alloc resv peak free                    alloc resv peak free
    run("profile:forward", (1.0, 1.0, 1.0, 9.0), (1.5, 1.0, 1.5, 7.0))
    assert vram_ledger.step_peak_bytes() == 2 * GIB
    run("process", (1.0, 1.0, 1.0, 9.0), (1.0, 1.0, 1.0, 0.0))
    assert vram_ledger.step_peak_bytes() == 2 * GIB, "init mappings are not steps"
