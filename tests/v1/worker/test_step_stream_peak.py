# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The step's own streams are part of the promise the KV budget is made from.

The profile forward runs one band, so a stream the model holds at whole-step
width is never alive while the peak is measured, and the KV budget is then made
from a step narrower than the scheduler admits: the first wide step pays for the
difference with an allocation failure whose stack names whatever happens to ask
for memory next. The fix has to be a number, so these tests pin the number and,
because a measurement that always reads zero would look identical, they pin the
cases where it must NOT count: a view into a wider buffer has no cost per row,
and a step that declared nothing has no streams.

Each test also needs the instrument to be able to see a wide block at all, so
the census is run over a block the test allocates and then over nothing: a
census that could not count it would certify any budget.
"""

import gc

import pytest
import torch

from vllm.utils import lk_moe_env, vram_contract
from vllm.v1.worker.gpu import super_chunk_plan

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="streams and blocks are CUDA memory")

STEP_ROWS = 32768
BAND_ROWS = 1024
WIDTH = 2048
BF16_BYTES_PER_ROW = WIDTH * 2


@pytest.fixture(autouse=True)
def step_width(monkeypatch):
    """A step of STEP_ROWS rows, read the way every reader reads it."""
    from vllm.utils import lk_moe_env

    monkeypatch.setenv("LK_MOE_HYBRID_ENABLED", "1")
    monkeypatch.setenv("LK_GPU_PREFILL_MIN_TOKENS", str(BAND_ROWS))
    monkeypatch.setenv("LK_GPU_PREFILL_SUB_M", str(STEP_ROWS))
    assert lk_moe_env.get_super_chunk_size() == STEP_ROWS, (
        "the step width did not arrive through its one leaf"
    )
    super_chunk_plan.declare_step_streams()
    super_chunk_plan._STEP_STREAM_COSTS.clear()
    yield
    super_chunk_plan.declare_step_streams()
    super_chunk_plan._STEP_STREAM_COSTS.clear()


def stream(rows: int = BAND_ROWS) -> torch.Tensor:
    return torch.zeros(rows, WIDTH, dtype=torch.bfloat16, device="cuda")


@requires_cuda
def test_a_declared_stream_is_paid_for_at_the_rows_a_step_can_have():
    """The measurement, and the zero it replaces: nothing declared is nothing paid."""
    assert super_chunk_plan.step_stream_peak_bytes() == 0
    kept = (stream(), stream())
    super_chunk_plan.declare_step_streams(*kept)
    assert super_chunk_plan.step_stream_peak_bytes() == (
        2 * STEP_ROWS * BF16_BYTES_PER_ROW
    )


@requires_cuda
def test_a_stream_of_the_step_rows_is_paid_for_once_at_its_own_size():
    """Extrapolating what is already a whole step must not multiply it again."""
    kept = stream(STEP_ROWS)
    super_chunk_plan.declare_step_streams(kept)
    assert super_chunk_plan.step_stream_peak_bytes() == (
        STEP_ROWS * BF16_BYTES_PER_ROW
    )


@requires_cuda
def test_a_view_into_a_wider_buffer_costs_nothing_because_it_has_no_rows_of_its_own():
    """The guard, with the control that shows the guard is the one deciding.

    A band's slice names bytes its parent already pays for. Reading its row count
    as a cost per row would charge the same storage at the step's width on top of
    the parent's own price, so a correct stage would be budgeted twice over.
    """
    parent = stream(4 * BAND_ROWS)
    super_chunk_plan.declare_step_streams(parent[:BAND_ROWS])
    assert super_chunk_plan.step_stream_peak_bytes() == 0
    assert list(dict(super_chunk_plan.step_stream_terms()))[0].endswith(" view"), (
        "a printed zero must say it is a view, not look like an unpriced stream"
    )
    super_chunk_plan.declare_step_streams(parent)
    assert super_chunk_plan.step_stream_peak_bytes() > 0


def test_a_stream_that_prices_to_nothing_is_a_bug_not_a_zero():
    """A named stream costing 0 would make the promise quietly incomplete."""
    with pytest.raises(ValueError, match="no business in the promise"):
        super_chunk_plan.declare_step_stream_bytes("component.stage", lambda rows: 0)
    assert super_chunk_plan._STEP_STREAM_COSTS == {}, "rejection must not register"
    assert super_chunk_plan.step_stream_peak_bytes() == 0


def test_a_narrower_redeclaration_cannot_lower_the_promise(monkeypatch):
    """A draft model registers the same stream name with its own geometry.

    Last-write-wins would let whichever component registered last decide the
    promise, so the term has to be the widest thing any registration saw.
    """
    monkeypatch.setattr(lk_moe_env, "get_super_chunk_size", lambda: 1024)
    super_chunk_plan.declare_step_stream_bytes(
        "component.stage", lambda rows: rows * 64
    )
    wide = super_chunk_plan.step_stream_peak_bytes()
    assert wide == 1024 * 64, wide
    super_chunk_plan.declare_step_stream_bytes("component.stage", lambda rows: rows * 8)
    assert super_chunk_plan.step_stream_peak_bytes() == wide, "a draft must not shrink"
    super_chunk_plan.declare_step_stream_bytes(
        "component.stage", lambda rows: rows * 128
    )
    assert super_chunk_plan.step_stream_peak_bytes() > wide, "a wider one must grow it"


def test_an_engine_without_a_token_axis_says_its_promise_is_empty(monkeypatch):
    """super_chunk_size == 0 prices every row term at 0, which must not read as a bug.

    Refusing to boot such an engine would be a new silent path in the wrong
    direction; printing bare zeros instead would be the old one.
    """
    monkeypatch.setattr(lk_moe_env, "get_super_chunk_size", lambda: 0)
    super_chunk_plan.declare_step_stream_bytes(
        "component.stage", lambda rows: rows * 64
    )
    terms = dict(super_chunk_plan.step_stream_terms())
    assert terms["component.stage no-step"] == 0, terms
    assert all(value == 0 for value in terms.values()), terms
    assert all(" no-step" in name for name in terms), terms
    monkeypatch.setattr(lk_moe_env, "get_super_chunk_size", lambda: 1024)
    priced = dict(super_chunk_plan.step_stream_terms())
    assert priced["component.stage"] == 1024 * 64, priced


@requires_cuda
def test_the_promise_survives_the_step_the_excuse_does_not():
    """The collector must not rewrite the budget, and a leak must stay visible.

    The promise sizes the KV pool once, at boot, when the profile forward's rows
    are long gone; the census asks about one live step. Gate the promise on
    liveness and the pool is sized by the collector's timing -- which is what
    this did before, reading 0 at every boot while looking like a clean account.
    """
    kept = [stream(), stream()]
    super_chunk_plan.declare_step_streams(*kept)
    promised = super_chunk_plan.step_stream_peak_bytes()
    assert promised == 2 * STEP_ROWS * BF16_BYTES_PER_ROW
    del kept
    gc.collect()
    assert super_chunk_plan.step_stream_peak_bytes() == promised, (
        "the KV budget must not be sized by when the collector runs"
    )
    assert super_chunk_plan.step_stream_tensors() == (), (
        "a stream that outlived its step must still be invisible to the census"
    )


@requires_cuda
def test_a_stream_allocated_inside_a_component_is_paid_once_per_step_not_per_layer():
    """61 layers running one component must not make its streams cost 61 times.

    A component that allocates and frees inside its own call is never in the
    argument list of `declare_step_streams`, so it names its cost instead. The
    name is what keeps a step's stream the cost of one stream.
    """
    bytes_per_row = WIDTH * 2
    super_chunk_plan.declare_step_stream_bytes(
        "layer.component", lambda rows: rows * bytes_per_row
    )
    one = super_chunk_plan.step_stream_peak_bytes()
    assert one == STEP_ROWS * bytes_per_row
    for _ in range(61):
        super_chunk_plan.declare_step_stream_bytes(
            "layer.component", lambda rows: rows * bytes_per_row
        )
    assert super_chunk_plan.step_stream_peak_bytes() == one
    kept = stream()
    super_chunk_plan.declare_step_streams(kept)
    assert super_chunk_plan.step_stream_peak_bytes() == (
        one + STEP_ROWS * bytes_per_row
    ), "a named cost and a held stream are different buffers and both cost"


@requires_cuda
def test_a_held_stream_is_named_by_the_shape_that_costs():
    """The name must carry the geometry, or the term it names cannot be checked."""
    kept = stream()
    super_chunk_plan.declare_step_streams(kept)
    terms = dict(super_chunk_plan.step_stream_terms())
    assert list(terms) == [f"held:{BAND_ROWS}x{WIDTH} {torch.bfloat16}"]
    assert terms[f"held:{BAND_ROWS}x{WIDTH} {torch.bfloat16}"] == (
        STEP_ROWS * BF16_BYTES_PER_ROW
    )


def test_the_terms_the_promise_prints_are_the_ones_it_sums():
    """A report that derived its own numbers is how a promise hides a term."""
    super_chunk_plan.declare_step_stream_bytes(
        "component.stage", lambda rows: rows * (WIDTH * 2)
    )
    terms = dict(super_chunk_plan.step_stream_terms())
    assert sum(terms.values()) == super_chunk_plan.step_stream_peak_bytes()
    assert terms["component.stage"] == STEP_ROWS * WIDTH * 2
    assert list(terms) == ["component.stage"], "an unnamed term cannot be found"
    super_chunk_plan._STEP_STREAM_COSTS.clear()


def test_the_contract_pays_both_terms_a_step_holds_at_once(monkeypatch):
    """The step's rows stay live while the indexer allocates its logits inside
    them (qsa_indexer.py:647), so a step that has both pays for both.
    """
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "512")
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB", "2048")
    config = _config(length=262144)
    indexer = vram_contract.declared_peak_bytes(config, step_streams=0)
    assert vram_contract.declared_peak_bytes(
        config, step_streams=indexer // 2
    ) == indexer + indexer // 2
    over = 4 * indexer
    assert vram_contract.declared_peak_bytes(config, step_streams=over) == (
        over + indexer
    )
    assert vram_contract.headroom_bytes(indexer // 2, over) == over


def _config(length: int):
    from types import SimpleNamespace

    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=length),
        scheduler_config=SimpleNamespace(max_num_seqs=512),
        kernel_config=SimpleNamespace(sparse_indexer_topk_backend="deep_select"),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
