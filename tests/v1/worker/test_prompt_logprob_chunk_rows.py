# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prompt-logprob logits chunking: bound the rows by the element budget.

The chunk materializes ``rows x vocab`` logits (the all-gather output and the
top-k workspace both scale with it). A fixed 1024 rows is fine for a 152k
vocabulary and ruinous for a 248k one: measured 2026-11-11 on qwen3.6 x2
5060 Ti, 1024 x 248,320 bf16 is 486 MiB, and that single buffer was the reason
a prompt-logprobs request OOM'd while plain requests served fine.

The rule is the same one the rest of the super-chunk work follows: a component
bounds its peak by the chunk size, it does not get a bigger reserve.
"""

from types import SimpleNamespace

import torch

import vllm.v1.worker.gpu.sample.prompt_logprob as plp
from vllm.v1.worker.gpu.sample.prompt_logprob import (
    CHUNK_SIZE,
    TOPK_MAX_ELEMENTS,
    compute_prompt_logprobs_with_chunking,
    prompt_logprob_chunk_rows,
)

QWEN36_VOCAB = 248320


def test_rows_are_bounded_by_the_element_budget():
    rows = prompt_logprob_chunk_rows(QWEN36_VOCAB)
    assert rows * QWEN36_VOCAB <= TOPK_MAX_ELEMENTS, rows
    # 486 MiB -> 128 MiB at this vocabulary.
    assert rows * QWEN36_VOCAB * 2 <= 128 * 1024 * 1024, rows
    assert 0 < rows <= CHUNK_SIZE


def test_small_vocabulary_keeps_the_engine_chunk():
    # Control: a vocabulary that fits the budget must not be split further than
    # the engine chunk, otherwise the change would cost throughput for nothing.
    assert prompt_logprob_chunk_rows(1024) == CHUNK_SIZE
    assert prompt_logprob_chunk_rows(None) == CHUNK_SIZE
    assert prompt_logprob_chunk_rows(0) == CHUNK_SIZE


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
    # Control for the test above: with the old unbounded chunk the same call
    # would materialize every row at once. If this passes as well, the
    # assertion above proved nothing about the bound.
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
