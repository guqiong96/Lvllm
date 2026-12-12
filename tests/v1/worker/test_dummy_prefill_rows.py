# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The step that sizes the KV budget has to be a prefill step, and say so.

``InputBatch.make_dummy`` built every request as continuing a sequence, so a
32,768-row dummy step was a decode step to everything downstream: the served
prefill's allocations were never the ones measured, and a wide step run after
the KV cache exists was refused outright --
``ValueError: QSA decode rows must form a uniform request batch``.
The two labels disagree by construction once a request carries more rows than a
decode step holds, so the tests here pin the label, the relation it must keep,
and the exact batch check that used to fire.
"""

import ast
import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu import super_chunk_view
from vllm.v1.worker.gpu.input_batch import mark_prefill_rows, set_dummy_context

# 1 token plus 2 drafted ones: what one request of a decode step carries.
DECODE_QUERY_LEN = 3


class _Rows:
    """Only the fields the marker and the context fabricator touch.

    ``seq_lens`` equals the query length, which is what ``make_dummy`` sets and
    what ``set_dummy_context`` then lengthens.
    """

    def __init__(self, scheduled: list[int]):
        scheduled_np = np.asarray(scheduled, dtype=np.int32)
        self.num_scheduled_tokens = scheduled_np
        self.prefill_len_np = np.zeros_like(scheduled_np)
        self.num_computed_tokens_np = np.zeros_like(scheduled_np)
        self.num_computed_prefill_tokens_np = np.zeros_like(scheduled_np)
        self.is_prefilling_np = np.zeros(len(scheduled), dtype=np.bool_)
        self.has_prefill = False
        self.decode_graph_eligible = True
        self.num_tokens = int(scheduled_np.sum())
        self.num_reqs = len(scheduled)
        self.max_query_len = None
        self.seq_lens = torch.tensor(scheduled, dtype=torch.int32)
        self.seq_lens_cpu_upper_bound = torch.tensor(scheduled, dtype=torch.int32)
        self.query_start_loc_np = np.concatenate(
            ([0], np.cumsum(scheduled_np, dtype=np.int32))
        )
        self.positions = torch.zeros(self.num_tokens, dtype=torch.int64)

    def relation_holds(self) -> bool:
        """``is_prefilling_np`` is documented as ``computed < prefill_len``."""
        return bool(
            np.array_equal(
                self.is_prefilling_np,
                self.num_computed_prefill_tokens_np < self.prefill_len_np,
            )
        )


class _BlockTables:
    """Just the two arrays ``set_dummy_context`` reads off the runner's."""

    def __init__(self, block_size: int):
        self.block_sizes = [block_size]
        self.input_block_tables = []


def _with_context(scheduled: list[int], context_len: int = 1024):
    rows = _Rows(scheduled)
    mark_prefill_rows(rows, DECODE_QUERY_LEN)
    set_dummy_context(
        rows,
        _BlockTables(16),
        context_len,
        [64],
        max_model_len=4096,
        input_block_tables=[torch.zeros(len(scheduled), 64, dtype=torch.int32)],
    )
    return rows


def test_a_step_wider_than_a_decode_step_is_marked_prefilling():
    rows = _Rows([64] * 512)  # 32,768 rows, the width the scheduler admits
    mark_prefill_rows(rows, DECODE_QUERY_LEN)
    assert rows.is_prefilling_np.all(), "a 64-row request is not a decode step"
    assert rows.has_prefill and not rows.decode_graph_eligible
    assert rows.relation_holds()
    assert int(rows.prefill_len_np.sum()) == 32_768


def test_a_uniform_decode_step_keeps_its_decode_label():
    """The control: without this the marker is just a prefill-forcing switch."""
    rows = _Rows([DECODE_QUERY_LEN] * 8)
    mark_prefill_rows(rows, DECODE_QUERY_LEN)
    assert not rows.is_prefilling_np.any()
    assert not rows.has_prefill and rows.decode_graph_eligible


def test_only_the_requests_carrying_more_rows_than_a_decode_step_are_marked():
    rows = _Rows([DECODE_QUERY_LEN, 64])
    mark_prefill_rows(rows, DECODE_QUERY_LEN)
    assert rows.is_prefilling_np.tolist() == [False, True]
    assert rows.has_prefill and not rows.decode_graph_eligible
    assert rows.relation_holds()


@dataclasses.dataclass
class _Meta:
    """The fields the QSA child view reads, with the defaults it replaces."""

    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    common_slot_mapping: torch.Tensor
    seq_lens: torch.Tensor
    query_start_loc: torch.Tensor
    k_work_metadata: torch.Tensor
    token_to_req: torch.Tensor
    logical_positions: torch.Tensor
    visible_blocks: torch.Tensor
    compress_ratio: int = 4
    decode_query_len: int = DECODE_QUERY_LEN
    num_actual_tokens: int = 0
    num_decodes: int = 0
    num_decode_tokens: int = 0
    num_prefills: int = 0
    num_prefill_tokens: int = 0
    max_query_len: int = 0
    max_seq_len: int = 0


def _band(row_prefilling: list[bool] | None, pass_labels: bool = True):
    """One 32-row band of a 64-row, two-request step: 16 rows per request."""
    scheduled = [16, 48]
    rows = _Rows(scheduled)
    mark_prefill_rows(rows, DECODE_QUERY_LEN)
    if row_prefilling is not None:
        # The state make_dummy used to hand every caller: nothing prefilling.
        rows.is_prefilling_np = np.asarray(row_prefilling, dtype=np.bool_)
    meta = _Meta(
        block_table=torch.zeros(2, 4, dtype=torch.int32),
        slot_mapping=torch.zeros(64, dtype=torch.int64),
        common_slot_mapping=torch.zeros(64, dtype=torch.int64),
        seq_lens=torch.tensor(scheduled, dtype=torch.int32),
        query_start_loc=torch.tensor([0, *np.cumsum(scheduled)], dtype=torch.int32),
        k_work_metadata=torch.zeros(4, 2, dtype=torch.int32),
        token_to_req=torch.tensor(
            [0] * scheduled[0] + [1] * scheduled[1], dtype=torch.int64
        ),
        logical_positions=torch.arange(64, dtype=torch.int64),
        visible_blocks=torch.zeros(64, dtype=torch.int32),
    )
    return super_chunk_view._view_qsa_indexer(
        meta, 0, 32, [0, 1], rows.is_prefilling_np if pass_labels else None
    )


def test_a_marked_band_has_no_decode_rows_to_be_uniform_about():
    child = _band(None)
    assert child.num_decode_tokens == 0, child.num_decode_tokens
    assert child.num_prefill_tokens == 32
    # The product qsa_indexer.py:432 compares, with the view's own numbers.
    assert child.num_decodes * child.decode_query_len == child.num_decode_tokens


def test_the_same_band_unlabelled_is_the_step_qsa_indexer_refused():
    """The failure this exists for, kept as the must-fail control."""
    child = _band([False, False])
    assert child.num_decode_tokens == 32, "unlabelled rows are counted as decodes"
    assert child.num_decodes * DECODE_QUERY_LEN != child.num_decode_tokens, (
        "then the uniform-request check has nothing to complain about, and the "
        "guard under test stopped meaning anything"
    )


def test_a_view_without_labels_refuses_rather_than_guessing():
    with pytest.raises(ValueError, match="is_prefilling"):
        _band(None, pass_labels=False)


def test_inventing_context_keeps_a_wide_step_prefilling():
    """The step ② measures is wide *and* long: both shapes at once.

    ``set_dummy_context`` was written for a decode step continuing a prefix, and
    it fills every request's computed-prefill count with the context.  Without
    the prompt growing with it, the label the marker just set would be
    contradicted the moment context appears.
    """
    rows = _with_context([64] * 8)
    assert rows.is_prefilling_np.all(), rows.is_prefilling_np
    assert rows.relation_holds()
    assert int(rows.seq_lens[0]) == 64 + 1024


def test_inventing_context_keeps_a_decode_step_decoding():
    """The control: a uniform decode step must come out as it went in."""
    rows = _with_context([DECODE_QUERY_LEN] * 8)
    assert not rows.is_prefilling_np.any()
    assert rows.relation_holds()


def _source(path: str) -> str:
    return (Path(__file__).resolve().parents[3] / path).read_text(encoding="utf-8")


def test_the_dummy_is_marked_before_any_context_is_invented():
    """Marking after the context is added would label the step back to decode."""
    body = next(
        node
        for node in ast.walk(ast.parse(_source("vllm/v1/worker/gpu/model_runner.py")))
        if isinstance(node, ast.FunctionDef) and node.name == "execute_model"
    )
    marked = [
        node.lineno
        for node in ast.walk(body)
        if isinstance(node, ast.Call) and ast.unparse(node).startswith("mark_prefill_rows(")
    ]
    context = [
        node.lineno
        for node in ast.walk(body)
        if isinstance(node, ast.Call) and ast.unparse(node).startswith("set_dummy_context(")
    ]
    assert marked, "the dummy batch is never labelled"
    assert all(line < min(context) for line in marked) if context else True


def test_the_bound_between_decode_and_prefill_rows_has_one_home():
    tree = ast.parse(_source("vllm/v1/worker/gpu/input_batch.py"))
    named = [
        node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    ]
    assert named.count("mark_prefill_rows") == 1
    sources = [
        "vllm/v1/worker/gpu/input_batch.py",
        "vllm/v1/worker/gpu/model_runner.py",
    ]
    labelled = sum(
        ast.unparse(node).startswith("mark_prefill_rows(")
        for src in sources
        for node in ast.walk(ast.parse(_source(src)))
        if isinstance(node, ast.Call)
    )
    assert labelled == 1, "labelling the same batch in two places will drift"
