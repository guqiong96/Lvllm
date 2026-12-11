# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prompt-logprob logits chunking: bound the rows by the byte budget.

The chunk materializes ``rows x vocab`` logits (the all-gather output and the
top-k workspace both scale with it). A fixed 1024 rows is fine for a 152k
vocabulary and ruinous for a 248k one: measured 2026-11-11 on qwen3.6 x2
5060 Ti, 1024 x 248,320 bf16 is 486 MiB, and that single buffer was the reason
a prompt-logprobs request OOM'd while plain requests served fine.

The budget is in bytes, and bytes are rows x vocab x the element size the head
really writes: the same elements cost twice as much in an fp32 head
(``--hf-overrides '{"head_dtype": "float32"}'``), which no element count shows.

The rule is the same one the rest of the super-chunk work follows: a component
bounds its peak by the chunk size, it does not get a bigger reserve.
"""

import logging
from types import SimpleNamespace

import pytest
import torch

import vllm.v1.worker.gpu.sample.prompt_logprob as plp
from vllm.v1.worker.gpu.sample.prompt_logprob import (
    CHUNK_SIZE,
    TOPK_MAX_BYTES,
    PromptLogprobsWorker,
    compute_prompt_logprobs_with_chunking,
    prompt_logprob_chunk_rows,
)

QWEN36_VOCAB = 248320
BF16 = torch.bfloat16
FP32 = torch.float32


def test_rows_are_bounded_by_the_byte_budget():
    rows = prompt_logprob_chunk_rows(QWEN36_VOCAB, BF16)
    assert rows * QWEN36_VOCAB * BF16.itemsize <= TOPK_MAX_BYTES, rows
    # 486 MiB -> 128 MiB at this vocabulary.
    assert rows * QWEN36_VOCAB * 2 <= 128 * 1024 * 1024, rows
    assert 0 < rows <= CHUNK_SIZE


def test_small_vocabulary_keeps_the_engine_chunk():
    # Control: a vocabulary that fits the budget must not be split further than
    # the engine chunk, otherwise the change would cost throughput for nothing.
    assert prompt_logprob_chunk_rows(1024, BF16) == CHUNK_SIZE
    assert prompt_logprob_chunk_rows(None, BF16) == CHUNK_SIZE
    assert prompt_logprob_chunk_rows(0, BF16) == CHUNK_SIZE


def test_the_dtype_the_head_writes_costs_rows():
    """An fp32 head holds the same elements in twice the bytes.

    A budget in elements cannot see that, so a head configured for fp32 would
    have run at the bf16 row count and materialized twice the promised buffer.
    """
    wide = prompt_logprob_chunk_rows(QWEN36_VOCAB, FP32)
    assert wide * QWEN36_VOCAB * FP32.itemsize <= TOPK_MAX_BYTES, wide
    assert wide == prompt_logprob_chunk_rows(QWEN36_VOCAB, BF16) // 2, wide
    # Control: a vocabulary that fits either way must not be split by the dtype.
    assert prompt_logprob_chunk_rows(1024, FP32) == prompt_logprob_chunk_rows(1024, BF16)


def test_the_worker_derives_its_rows_from_the_same_dtype():
    worker = PromptLogprobsWorker(
        max_num_reqs=1,
        device=torch.device("cpu"),
        vocab_size=QWEN36_VOCAB,
        logits_dtype=FP32,
    )
    assert worker.chunk_rows == prompt_logprob_chunk_rows(QWEN36_VOCAB, FP32)


def fake_scores(logits, k, ids, logits_mode):
    """Stand-in for the Triton top-k path, so the loop runs on CPU."""
    n, vocab = logits.shape
    k = min(k, vocab)
    return SimpleNamespace(
        logprob_token_ids=torch.zeros(n, k, dtype=torch.int64),
        logprobs=torch.zeros(n, k),
        selected_token_ranks=torch.zeros(n),
    )


def test_the_loop_uses_the_bound_and_covers_every_row_once(monkeypatch):
    monkeypatch.setattr(plp, "compute_topk_scores", fake_scores)
    n, vocab, rows = 23, 64, 5
    seen = []

    def logits_fn(hidden: torch.Tensor) -> torch.Tensor:
        seen.append(hidden.shape[0])
        return torch.zeros(hidden.shape[0], vocab)

    hidden = torch.zeros(n, 4)
    ids = torch.zeros(n, dtype=torch.int64)
    scores = compute_prompt_logprobs_with_chunking(
        ids, hidden, logits_fn, 1, "raw_logprobs", chunk_rows=rows
    )
    assert max(seen) <= rows, seen
    assert sum(seen) == n, seen
    assert torch.isfinite(scores[1]).all()


def test_control_the_parameter_is_what_bounds_the_rows(monkeypatch):
    # Control: with an unbounded chunk the same call materializes every row
    # at once, so the bound assertion in the test above is not vacuous.
    monkeypatch.setattr(plp, "compute_topk_scores", fake_scores)
    n, vocab = 23, 64
    seen = []

    def logits_fn(hidden: torch.Tensor) -> torch.Tensor:
        seen.append(hidden.shape[0])
        return torch.zeros(hidden.shape[0], vocab)

    hidden = torch.zeros(n, 4)
    ids = torch.zeros(n, dtype=torch.int64)
    compute_prompt_logprobs_with_chunking(
        ids, hidden, logits_fn, 1, "raw_logprobs", chunk_rows=CHUNK_SIZE
    )
    assert seen == [n], seen


@pytest.fixture
def budget_lines(monkeypatch):
    """Messages the budget emitted (its logger does not propagate)."""
    messages: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    handler = _Capture()
    plp.logger.addHandler(handler)
    level = plp.logger.level
    plp.logger.setLevel(logging.INFO)
    monkeypatch.setattr(plp, "_BUDGET_REPORTED", set())
    monkeypatch.setattr(plp, "TOPK_MAX_BYTES", 1 << 20)
    try:
        yield lambda: [m for m in messages if "[plp-budget]" in m]
    finally:
        plp.logger.removeHandler(handler)
        plp.logger.setLevel(level)


def test_a_wider_dtype_than_budgeted_says_the_bytes(budget_lines):
    """The cap was set with a dtype; the tensor knows its own.

    Without this line a head that writes fp32 costs twice the promise and the
    only symptom is an allocation failure far from the reason.
    """
    plp.note_logits_budget(torch.zeros(16, 32 * 1024, dtype=FP32), 16)
    lines = budget_lines()
    assert len(lines) == 1, lines
    assert "the rows are capped, the bytes are not" in lines[0], lines[0]
    assert "= 2 MiB over the 1 MiB budget" in lines[0], lines[0]
    plp.note_logits_budget(torch.zeros(16, 32 * 1024, dtype=FP32), 16)
    assert len(budget_lines()) == 1, budget_lines()


def test_a_chunk_inside_the_budget_says_nothing(budget_lines):
    # Control: the same shape one byte per element narrower is within budget,
    # so the warning above is the bytes and not the shape being reported.
    plp.note_logits_budget(torch.zeros(16, 32 * 1024, dtype=BF16), 16)
    assert budget_lines() == []


# (1 MiB) // (vocab + 1) columns // the element size the tensor really has.
@pytest.mark.parametrize("dtype, want", [(BF16, 511), (FP32, 255)])
def test_the_topk_blocks_are_bounded_in_bytes_too(monkeypatch, dtype, want):
    """The top-k call is capped by the same budget, on the tensor's own dtype.

    Its workspace scales with rows x k, so a block count derived from an
    assumed element size would double it for an fp32 head while the chunk rows
    looked fine.
    """
    monkeypatch.setattr(plp, "TOPK_MAX_BYTES", 1 << 20)
    vocab, rows = 1024, 3 * want + 1
    seen: list[int] = []

    def record(logits, k, ids, logits_mode):
        seen.append(logits.shape[0])
        return fake_scores(logits, k, ids, logits_mode)

    monkeypatch.setattr(plp, "compute_topk_scores", record)
    hidden = torch.zeros(rows, 4, dtype=dtype)
    compute_prompt_logprobs_with_chunking(
        torch.zeros(rows, dtype=torch.int64),
        hidden,
        lambda h: torch.zeros(h.shape[0], vocab, dtype=dtype),
        -1,
        "raw_logprobs",
        chunk_rows=rows,
    )
    assert max(seen) == want, seen
    assert sum(seen) == rows, seen
