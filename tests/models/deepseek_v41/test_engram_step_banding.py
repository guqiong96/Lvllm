# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Engram layer on a super-chunk step.

Engram reads no batch metadata: it takes the step's n-gram hashes and writes a
gated update into the residual stream, one token row at a time. That is not a
reason to run it over the whole step. On DeepSeek-V4.1-Flash / 2x3090 the wide
step (12288 rows, inner 1024) sized `wkv`'s output by the step, and the TP
all-gather of it -- 12288 x 5 x 5120 x 2 B -- asked for 600 MiB on a worker
allowed 16.44 GiB and killed the engine (measured 2026-12-10). Every other
per-token stage of that step already walked bands.

A band's hashes are rows [lo, hi) of the step while the looked-up rows are
indexed by STEP row, so the row window is the whole risk here. `wkv` is faked as
a column gather and the CPU gate is row-local by construction, which keeps the
banded-versus-single-pass comparison bit-exact: a dropped row offset cannot hide
in floating-point noise. The CUDA test runs the real fused kernel on a band.
"""

import ast
import inspect
from pathlib import Path

import pytest
import torch

from vllm.models.deepseek_v41.common import engram as engram_mod
from vllm.v1.worker.gpu.super_chunk_plan import SuperChunkPlan

Engram = engram_mod.Engram

N_HASH_COLS = 8
HEAD_DIM = 64
DIM = 64
HC_MULT = 4
KV_WIDTH = (HC_MULT + 1) * DIM
INNER = 1024
TOTAL = 4118
PLAN_END = 4058  # rows past this are the step's padding


class FakeTable:
    tp_size = 1
    dp_size = 1
    n_hash_cols = N_HASH_COLS


class FakeWkv:
    """Row-local and exact: the band's rows are its own columns of the lookup.
    The first value it sees says which staged row the band actually carried."""

    def __init__(self, rows, firsts=None):
        self.rows = rows
        self.firsts = firsts

    def __call__(self, values):
        assert values.ndim == 2
        self.rows.append(values.shape[0])
        if self.firsts is not None:
            self.firsts.append(values[0, 0].item())
        return values[:, :KV_WIDTH]


class FakeGate:
    """Row-local stand-in for the fused kernel, for the bit-exact comparison:
    elementwise only, so a CPU reduction order cannot masquerade as a band bug."""

    def __init__(self, rows):
        self.rows = rows

    def __call__(self, hidden_states, kv, token_mask, num_kv_tokens):
        self.rows.append((hidden_states.shape[0], kv.shape[0], int(num_kv_tokens)))
        assert kv.shape[0] >= num_kv_tokens, "the gate read past the band"
        update = kv[:num_kv_tokens].view(-1, HC_MULT + 1, DIM)[:, :HC_MULT]
        return hidden_states + hidden_states * update


class FakeEngram:
    layer_hash_index = 1
    use_sequence_parallel = False
    _gather_columns = None
    _batch = None
    _prefetch_done = None
    eps = 1e-6
    clamp_value = 10.0
    hc_mult = HC_MULT
    dim = DIM
    embed_tokens = FakeTable()
    embed = Engram.embed
    _ready_rows = Engram._ready_rows
    _forward_banded = Engram._forward_banded

    def __init__(self, staged_rows, wkv_rows, gate_rows, firsts=None, post_wkv=None):
        self.staged_rows = staged_rows
        self.q_weight = torch.zeros(HC_MULT, DIM, dtype=torch.bfloat16)
        self.k_weight = torch.zeros(HC_MULT, DIM, dtype=torch.bfloat16)
        self.wkv = FakeWkv(wkv_rows, firsts)
        self._post_wkv = post_wkv or FakeGate(gate_rows)


def make_step(total, plan_end, seed=7):
    generator = torch.Generator().manual_seed(seed)
    staged = torch.randn(
        total, N_HASH_COLS * 2, HEAD_DIM, generator=generator, dtype=torch.float32
    ).to(torch.bfloat16)
    # A hash id only says which staged rows a token reads; the row window is what
    # is under test, so every step row looks up something different.
    hash_ids = torch.randint(
        0,
        staged.shape[1],
        (total, N_HASH_COLS),
        generator=generator,
        dtype=torch.int32,
    )
    hidden = torch.randn(
        total, HC_MULT, DIM, generator=generator, dtype=torch.float32
    ).to(torch.bfloat16)
    mask = torch.ones(total, dtype=torch.bool)
    return staged, hash_ids, hidden, mask, SuperChunkPlan(
        inner=INNER, num_tokens=plan_end, bounds=token_bounds(total, plan_end)
    )


def token_bounds(total, plan_end, inner=INNER):
    return tuple(
        (lo, min(hi, plan_end))
        for lo, hi in zip(range(0, total, inner), range(inner, total + inner, inner))
        if min(hi, plan_end) > lo
    )


def install_plan(monkeypatch, plan):
    context = type("Ctx", (), {"super_chunk_plan": plan})()
    monkeypatch.setattr(engram_mod, "get_forward_context", lambda: context)
    monkeypatch.setattr(engram_mod, "is_forward_context_available", lambda: True)


def forward(self, hidden, hash_ids, mask):
    return Engram.forward(self, hidden, hash_ids, mask)


def test_a_wide_step_bands_the_engram_and_keeps_every_row(monkeypatch):
    staged, hash_ids, hidden, mask, plan = make_step(TOTAL, PLAN_END)
    self = FakeEngram(staged, [], [])
    install_plan(monkeypatch, plan)
    banded = forward(self, hidden, hash_ids, mask)
    # The reference has to be the plain step: with the plan still installed both
    # sides would walk bands and the comparison would say nothing.
    install_plan(monkeypatch, None)
    reference = forward(FakeEngram(staged, [], []), hidden, hash_ids, mask)
    assert not torch.equal(banded[:1], hidden[:1]), "the gate wrote nothing"
    # The plan owns rows [0, its end); what follows is the step's padding, and a
    # plain step would have gated those rows from stale lookups.
    assert torch.equal(banded[:PLAN_END], reference[:PLAN_END]), "banding changed a row"


def test_no_engram_stage_of_a_wide_step_sees_more_rows_than_the_plan_admits(monkeypatch):
    staged, hash_ids, hidden, mask, plan = make_step(TOTAL, PLAN_END)
    install_plan(monkeypatch, plan)
    wkv_rows, gate_rows = [], []
    forward(FakeEngram(staged, wkv_rows, gate_rows), hidden, hash_ids, mask)
    assert len(wkv_rows) == len(plan)
    assert max(wkv_rows) <= plan.inner, f"a stage ran at {max(wkv_rows)} rows"
    for rows, kv_rows, num_kv in gate_rows:
        assert rows <= plan.inner and kv_rows <= plan.inner
        assert num_kv == rows, "the gate read rows the band did not carry"


def test_a_plain_step_runs_the_engram_once(monkeypatch):
    staged, hash_ids, hidden, mask, _ = make_step(TOTAL, TOTAL)
    install_plan(monkeypatch, None)
    wkv_rows, gate_rows = [], []
    forward(FakeEngram(staged, wkv_rows, gate_rows), hidden, hash_ids, mask)
    assert wkv_rows == [TOTAL] and [rows for rows, _, _ in gate_rows] == [TOTAL]


def test_band_rows_come_from_the_plan_not_from_a_width(monkeypatch):
    staged, hash_ids, hidden, mask, _ = make_step(2600, 2600)
    bounds = ((0, 1024), (1024, 1300), (1300, 2600))
    install_plan(
        monkeypatch,
        SuperChunkPlan(inner=INNER, num_tokens=2600, bounds=bounds),
    )
    gate_rows, firsts = [], []
    forward(FakeEngram(staged, [], gate_rows, firsts), hidden, hash_ids, mask)
    assert [rows for rows, _, _ in gate_rows] == [1024, 276, 1300]
    assert firsts == [staged[lo, 0, 0].item() for lo, _ in bounds], (
        "a band carried staged rows from the wrong place in the step"
    )


def test_padding_rows_keep_the_stream_they_arrived_on(monkeypatch):
    staged, hash_ids, hidden, mask, plan = make_step(TOTAL, PLAN_END)
    install_plan(monkeypatch, plan)
    output = forward(FakeEngram(staged, [], []), hidden, hash_ids, mask)
    assert torch.equal(output[PLAN_END:], hidden[PLAN_END:])
    assert not torch.equal(output[:PLAN_END], hidden[:PLAN_END])


def test_a_dp_shared_table_refuses_a_wide_step(monkeypatch):
    staged, hash_ids, hidden, mask, plan = make_step(TOTAL, PLAN_END)
    install_plan(monkeypatch, plan)
    self = FakeEngram(staged, [], [])
    self.embed_tokens = type("T", (), {"tp_size": 2, "dp_size": 2, "n_hash_cols": N_HASH_COLS})()
    with pytest.raises(NotImplementedError, match="collective"):
        forward(self, hidden, hash_ids, mask)


def test_sequence_parallel_refuses_a_wide_step(monkeypatch):
    staged, hash_ids, hidden, mask, plan = make_step(TOTAL, PLAN_END)
    install_plan(monkeypatch, plan)
    self = FakeEngram(staged, [], [])
    self.use_sequence_parallel = True
    with pytest.raises(NotImplementedError, match="every rank"):
        forward(self, hidden, hash_ids, mask)


def test_the_batched_wkv_input_refuses_a_wide_step(monkeypatch):
    staged, hash_ids, hidden, mask, plan = make_step(TOTAL, PLAN_END)
    install_plan(monkeypatch, plan)
    self = FakeEngram(staged, [], [])
    self._batch = object()
    with pytest.raises(NotImplementedError, match="128-row tiles"):
        forward(self, hidden, hash_ids, mask)


def test_a_plan_that_cuts_rows_the_step_does_not_carry_is_an_error(monkeypatch):
    staged, hash_ids, hidden, mask, _ = make_step(2048, 2048)
    install_plan(
        monkeypatch,
        SuperChunkPlan(inner=INNER, num_tokens=3000, bounds=((0, 1024), (1024, 3000))),
    )
    with pytest.raises(ValueError, match="carries"):
        forward(FakeEngram(staged, [], []), hidden, hash_ids, mask)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused gate is a kernel")
def test_the_fused_gate_on_a_band_matches_the_whole_step(monkeypatch):
    staged, hash_ids, hidden, mask, plan = make_step(TOTAL, TOTAL, seed=11)
    self = FakeEngram(staged, [], [])
    self.staged_rows = staged.cuda()
    self._post_wkv = Engram._post_wkv.__get__(self)
    self.q_weight = torch.randn(HC_MULT, DIM, dtype=torch.bfloat16, device="cuda")
    self.k_weight = torch.randn(HC_MULT, DIM, dtype=torch.bfloat16, device="cuda")
    installed = [None]

    def context():
        return type("Ctx", (), {"super_chunk_plan": installed[0]})()

    monkeypatch.setattr(engram_mod, "get_forward_context", context)
    monkeypatch.setattr(engram_mod, "is_forward_context_available", lambda: True)
    whole = forward(self, hidden.cuda(), hash_ids.cuda(), mask.cuda())
    installed[0] = plan
    banded = forward(self, hidden.cuda(), hash_ids.cuda(), mask.cuda())
    assert torch.equal(banded, whole), "the fused gate did not honor the band window"


def test_the_step_width_has_one_home_in_the_engram():
    source = Path(inspect.getfile(engram_mod)).read_text()
    assert source.count("token_axis_bands(") == 1, "a second band walk appeared"
    for name in ("get_super_chunk_size", "LK_SUPER_CHUNK", "super_chunk_buffer_rows"):
        assert name not in source, f"{name}: the Engram sized a buffer by a width"
    slicing = {
        node.name
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef)
        for sub in ast.walk(node)
        if isinstance(sub, ast.Subscript)
        and isinstance(sub.value, ast.Attribute)
        and sub.value.attr == "staged_rows"
    }
    assert "_forward_banded" not in slicing
    assert slicing - {"prepare_embeddings"} == {"_ready_rows"}, f"{slicing} sliced rows too"
