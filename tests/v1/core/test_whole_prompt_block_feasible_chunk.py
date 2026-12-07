# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A prefill chunk chosen by the token budget alone can be block-infeasible.

Fine-grained groups (small sliding-window block sizes) charge block cost per
token, so a chunk that spans the whole prompt can need more blocks than the
pool has while a smaller chunk of the same prompt fits. Two things hid that:
the probe that finds a feasible width ran only on requests already being
chunked, and it asked the admission question (`apply_admission_cap=True`)
rather than the per-step allocation question, so with a group that answers
admission with a window-bounded reservation it reported every width feasible.

Shape: one sliding-window group, block 8, window 256, pool 200 blocks, a
2000-token prompt, and a token budget of 2048 so the budget asks for the whole
prompt in one step. Admission passes on the window; only the per-step demand of
the whole prompt is out of reach.
"""

import pytest
import torch

from tests.v1.core.utils import (
    create_requests,
    create_scheduler,
    new_sliding_window_layer,
)
from vllm.v1.outputs import ModelRunnerOutput

pytestmark = pytest.mark.cpu_test

BLOCK = 8
WINDOW = 256
BUDGET = 2048
PROMPT = 2000
NUM_BLOCKS = 200
# Every BLOCK tokens of this group cost one block, so the pool pays for at most
# this many rows in one step.
FEASIBLE = NUM_BLOCKS * BLOCK


def _window_resident_admission(scheduler):
    """Have the group answer admission with the blocks its window keeps
    resident, as a recycling-aware sliding-window manager does.
    """
    manager = scheduler.kv_cache_manager.coordinator.single_type_managers[0]
    resident = (WINDOW + BLOCK - 1) // BLOCK

    def get_num_blocks_to_reserve(request_id: str, num_tokens: int) -> int:
        return resident

    manager.get_num_blocks_to_reserve = get_num_blocks_to_reserve


def _make_scheduler():
    layer = new_sliding_window_layer(
        sliding_window=WINDOW,
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    return create_scheduler(
        num_blocks=NUM_BLOCKS,
        block_size=BLOCK,
        max_num_batched_tokens=BUDGET,
        max_model_len=BUDGET,
        kv_cache_layer_config=layer,
    )


def _model_output(req_id):
    """An intermediate prefill chunk samples nothing."""
    return ModelRunnerOutput(req_ids=[req_id], sampled_token_ids=[[]])


def test_a_whole_prompt_chunk_is_shrunk_not_refused():
    """The budget's whole-prompt width must be narrowed to what the pool can
    pay for, not handed back as nothing to schedule."""
    scheduler = _make_scheduler()
    _window_resident_admission(scheduler)
    (req,) = create_requests(num_requests=1, num_tokens=PROMPT, block_size=BLOCK)
    scheduler.add_request(req)

    out = scheduler.schedule()
    assert out.total_num_scheduled_tokens > 0, (
        "an infeasible whole-prompt chunk was retried instead of shrunk: the "
        "step scheduled nothing and the request cannot advance"
    )
    # The widest the pool can pay for, not a token shaved off a feasible chunk.
    assert FEASIBLE - 2 * BLOCK <= out.num_scheduled_tokens[req.request_id] <= FEASIBLE


def test_the_next_chunk_of_that_prompt_is_admitted_too():
    """Shrinking has to keep the prompt moving: shrinking once and then
    starving is the same livelock one step later."""
    scheduler = _make_scheduler()
    _window_resident_admission(scheduler)
    (req,) = create_requests(num_requests=1, num_tokens=PROMPT, block_size=BLOCK)
    scheduler.add_request(req)

    first = scheduler.schedule()
    assert first.total_num_scheduled_tokens > 0
    scheduler.update_from_output(first, _model_output(req.request_id))
    second = scheduler.schedule()
    assert second.total_num_scheduled_tokens > 0, (
        "the request advanced once and then stalled"
    )


def test_the_probe_prices_the_rows_the_allocator_will_ask_for():
    """`allocate_slots` pays for the chunk plus the lookahead rows, so the
    width the probe returns has to leave room for those rows as well."""
    scheduler = _make_scheduler()
    _window_resident_admission(scheduler)
    (req,) = create_requests(num_requests=1, num_tokens=PROMPT, block_size=BLOCK)
    scheduler.add_request(req)

    lookahead = 2 * BLOCK
    chunk = scheduler._largest_block_feasible_chunk(
        req,
        0,
        PROMPT,
        0,
        num_lookahead_tokens=lookahead,
        new_computed_blocks=scheduler.kv_cache_manager.empty_kv_cache_blocks.blocks,
    )
    assert chunk > 0
    manager = scheduler.kv_cache_manager
    needed = manager.coordinator.get_num_blocks_to_allocate(
        request_id=req.request_id,
        num_tokens=chunk + lookahead,
        new_computed_blocks=manager.empty_kv_cache_blocks.blocks,
        num_encoder_tokens=0,
        total_computed_tokens=0,
        num_local_computed_tokens=0,
        num_tokens_main_model=chunk,
    )
    assert needed <= manager.block_pool.get_num_free_blocks()


def test_a_preempted_prompt_comes_back_at_a_payable_width():
    """A preempted prompt holds no blocks and starts from row zero again, so its
    re-admission pays for the whole prompt at once: the width has to be narrowed
    there too, not only on a request's first step."""
    scheduler = _make_scheduler()
    _window_resident_admission(scheduler)
    (req,) = create_requests(num_requests=1, num_tokens=PROMPT, block_size=BLOCK)
    scheduler.add_request(req)

    first = scheduler.schedule()
    assert first.total_num_scheduled_tokens > 0
    scheduler.update_from_output(first, _model_output(req.request_id))
    scheduler.running.remove(req)
    scheduler._preempt_request(req, timestamp=0.0)
    assert req.num_computed_tokens == 0
    assert not any(scheduler.kv_cache_manager.get_block_ids(req.request_id)), (
        "preemption was expected to free the request's blocks"
    )

    resumed = scheduler.schedule()
    assert resumed.num_scheduled_tokens.get(req.request_id, 0) > 0, (
        "a preempted prompt was retried at a width the pool cannot pay"
    )
    assert resumed.num_scheduled_tokens[req.request_id] <= FEASIBLE


# A prompt wider than two feasible chunks, so the token budget asks for the
# whole rest of it as the second chunk.
LONG_NUM_BLOCKS = 100


def _make_long_scheduler():
    layer = new_sliding_window_layer(
        sliding_window=WINDOW,
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    return create_scheduler(
        num_blocks=LONG_NUM_BLOCKS,
        block_size=BLOCK,
        max_num_batched_tokens=BUDGET,
        max_model_len=BUDGET,
        kv_cache_layer_config=layer,
    )


def test_a_continuation_chunk_is_narrowed_not_preempted():
    """The pool prices a continuation chunk's rows too: once the first chunk is
    in, the recycling window is narrower than the budget's width, and the only
    way the scheduler had to answer that was to preempt itself - which leaves it
    recomputing the same chunk forever."""
    scheduler = _make_long_scheduler()
    _window_resident_admission(scheduler)
    (req,) = create_requests(num_requests=1, num_tokens=PROMPT, block_size=BLOCK)
    scheduler.add_request(req)

    first = scheduler.schedule()
    assert first.num_scheduled_tokens[req.request_id] > 0
    scheduler.update_from_output(first, _model_output(req.request_id))

    second = scheduler.schedule()
    assert second.num_scheduled_tokens.get(req.request_id, 0) > 0, (
        "the continuation chunk was refused outright"
    )
    assert req.num_preemptions == 0, "the request self-preempted to recompute a chunk"
