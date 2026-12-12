# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The step that sizes the KV budget reads text and visits the experts.

Two ways this can be silently false. The ids can be a constant -- the buffer
`make_dummy` leaves behind -- and then every token routes to the same expert, so
the grouped buffers a served step pays for are measured empty and the first wide
step asks for that memory from a budget that never counted it. Or the ids can be
real and the coverage instrument can stop counting, which turns a measured fact
back into an assumption. So each test carries the case where it must fail.
"""

import pytest
import torch

from vllm.model_executor.layers.fused_moe import expert_coverage
from vllm.model_executor.warmup.warmup_text import (
    WARMUP_TEXT,
    warmup_input_ids,
    warmup_text_ids,
)


class _Tokenizer:
    """Maps each word to a stable id, the way a real one maps text to ids."""

    def __init__(self, vocab_size: int = 4096):
        self.vocab_size = vocab_size

    def encode(self, text, add_special_tokens=True):
        return [hash(w) % self.vocab_size for w in text.split()]


def test_the_ids_start_with_real_text_and_then_walk_the_vocabulary():
    ids = warmup_input_ids(_Tokenizer(4096), 4096, 4096)
    text_ids = warmup_text_ids(_Tokenizer(4096), 4096)
    assert ids[: len(text_ids)].tolist() == text_ids, "the text must be read first"
    assert len(set(ids.tolist())) > 3_000, "the sweep must reach most of the table"
    assert int(ids.max()) < 4096 and int(ids.min()) >= 0
    # The control: a constant id buffer is what this replaces.
    assert len(set(torch.zeros(4096, dtype=torch.int64).tolist())) == 1


def test_the_sweep_is_the_vocabulary_divided_by_the_tokens_wanted():
    """No tunable: the stride is whatever is left of the table for the tokens."""
    tokenizer = _Tokenizer(8192)
    text_ids = warmup_text_ids(tokenizer, 8192)
    wanted = 64
    tail = warmup_input_ids(tokenizer, 8192, len(text_ids) + wanted).tolist()
    stride = max(1, 8192 // wanted)
    assert tail[len(text_ids) :][:3] == [0, stride, 2 * stride], tail[-3:]


def test_a_tokenizer_that_cannot_read_the_text_is_an_error_not_a_fallback():
    class _Blind:
        def encode(self, text, add_special_tokens=True):
            return []

    with pytest.raises(ValueError, match="yielded 0 ids"):
        warmup_input_ids(_Blind(), 4096, 128)
    with pytest.raises(ValueError, match="cannot have 0 tokens"):
        warmup_input_ids(_Tokenizer(), 4096, 0)


def test_the_text_is_long_enough_to_route_like_a_real_prompt():
    words = len(WARMUP_TEXT.split())
    assert words > 400, f"{words} words cannot spread over a wide step"


def test_coverage_counts_every_expert_the_step_gave_work():
    expert_coverage.begin()
    expert_coverage.note("layers.0", torch.tensor([[0, 1], [2, 3]]), 8)
    expert_coverage.note("layers.0", torch.tensor([[7, -1]]), 8)
    visited = expert_coverage.end()
    touched, total, cold = visited["layers.0"]
    assert (touched, total) == (5, 8), visited
    assert cold == [4, 5, 6], cold
    expert_coverage.note("layers.0", torch.tensor([[4]]), 8)
    assert expert_coverage.end() == {}, "a closed window counts nothing"


def test_an_unrecorded_step_reports_nothing_rather_than_everything():
    """The control for the instrument: without the window it says nothing."""
    expert_coverage.note("layers.0", torch.tensor([[0, 1, 2]]), 4)
    assert expert_coverage.end() == {}


def test_a_step_that_routes_everything_to_one_expert_is_visible():
    """The failure the ids exist to prevent has to show up as a number."""
    expert_coverage.begin()
    expert_coverage.note("layers.0", torch.zeros(64, 2, dtype=torch.int64), 512)
    touched, total, cold = expert_coverage.end()["layers.0"]
    assert (touched, total) == (1, 512), (touched, total)
    assert len(cold) == 8, cold


def test_the_profile_forward_reads_it_and_counts_the_experts():
    """The wiring, so the instrument cannot quietly stop being used.

    The measured peak is only honest while the profile step reads text and the
    coverage window brackets it; both are one argument away from being dropped.
    """
    import ast
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "vllm/v1/worker/gpu/model_runner.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    profile = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "profile_run"
    )
    calls = [ast.unparse(node) for node in ast.walk(profile) if isinstance(node, ast.Call)]
    assert any("warmup_input_ids(" in c for c in calls), calls
    assert any("input_ids=read_ids" in c for c in calls), calls
    assert any("expert_coverage.begin()" in c for c in calls), calls
    assert any("expert_coverage.end()" in c for c in calls), calls
