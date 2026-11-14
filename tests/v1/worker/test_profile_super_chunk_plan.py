# SPDX-License-Identifier: Apache-2.0
"""The memory profile must plan like serving (no GPU).

``GPUModelRunner._build_super_chunk_plan`` is the single gate that decides
whether a forward walks ``inner``-sized slices or runs at the full admitted
width. ``determine_available_memory`` profiles at ``max_num_tokens`` (=
``LK_GPU_PREFILL_SUB_M``), so if the gate closes for that forward, the
measured transient peak is one SUB_M-wide call while every real step is a
slice walk -- and the KV budget is shrunk by a reservation for a path that
never runs (qwen38 on 2x5060Ti: 2.83 GiB at SUB_M 32768, 1.48 GiB at 16384;
a slice walk would not track the wide row count at all).

It closed for exactly that reason: the dummy batch is built by
``InputBatch.make_dummy``, which hard-codes ``has_prefill=False``, so the
``if not input_batch.has_prefill`` gate returned before the plan was built.

The A/B pair below is the proof the test is not constant-true: the same wide,
``has_prefill=False`` batch must plan as a dummy run and must NOT plan as a
real step.
"""

from types import SimpleNamespace

import numpy as np

from vllm.v1.worker.gpu.model_runner import GPUModelRunner

INNER = 1024  # --max-num-batched-tokens
SUB_M = 32768  # LK_GPU_PREFILL_SUB_M
CUT_ALIGN = 4  # indexer_compress_ratio


def _runner():
    return SimpleNamespace(super_chunk_inner=INNER, super_chunk_cut_align=CUT_ALIGN)


def _batch(num_tokens: int, num_reqs: int, has_prefill: bool):
    """Mirror of what ``InputBatch`` carries into the gate.

    ``make_dummy`` splits the tokens evenly across ``num_reqs`` and leaves
    ``has_prefill`` False, which is the whole bug.
    """
    per = [num_tokens // num_reqs + (i >= num_reqs - num_tokens % num_reqs)
           for i in range(num_reqs)]
    assert sum(per) == num_tokens
    return SimpleNamespace(
        has_prefill=has_prefill,
        num_tokens=num_tokens,
        num_reqs=num_reqs,
        num_scheduled_tokens=np.array(per, dtype=np.int32),
    )


def _plan(batch, dummy_run: bool, capture_dummy: bool = False):
    return GPUModelRunner._build_super_chunk_plan(
        _runner(), batch, dummy_run, capture_dummy=capture_dummy
    )


def test_profile_dummy_walks_the_slices_serving_walks():
    """2 requests x 16384 rows at SUB_M=32768, inner=1024 -> 32 slices."""
    plan = _plan(_batch(SUB_M, 2, has_prefill=False), dummy_run=True)
    assert plan is not None, "profiling skipped the plan: act_head is one wide call"
    assert plan.active
    assert plan.num_tokens == SUB_M
    assert len(plan) == SUB_M // INNER
    for start, end in plan:
        assert end - start <= INNER
    assert [(s, e) for s, e in plan][0] == (0, INNER)
    assert [(s, e) for s, e in plan][-1] == (SUB_M - INNER, SUB_M)


def test_same_batch_does_not_plan_as_a_real_decode_step():
    """Control: the dummy branch must not leak into the real-step gate.

    Same shape as the test above, ``dummy_run=False`` and ``has_prefill=False``
    -- i.e. what a real batch looks like when it is not prefilling. It must
    stay a plain step, or decode would start walking a fake plan.
    """
    assert _plan(_batch(SUB_M, 2, has_prefill=False), dummy_run=False) is None


def test_uniform_decode_dummy_stays_one_call():
    """A uniform-decode dummy has exactly one query token per request."""
    assert _plan(_batch(2, 2, has_prefill=False), dummy_run=True) is None


def test_capture_dummy_is_refused():
    """A FULL graph replays one shape and cannot walk slices."""
    assert (
        _plan(_batch(SUB_M, 2, has_prefill=False), dummy_run=True, capture_dummy=True)
        is None
    )


def test_real_wide_prefill_still_plans():
    """Serving's shape: one request, 32768 new rows, has_prefill=True."""
    plan = _plan(_batch(SUB_M, 1, has_prefill=True), dummy_run=False)
    assert plan is not None and plan.active
    assert len(plan) == SUB_M // INNER


def test_narrow_step_needs_no_plan():
    """At or below `inner` the step is already one slice (both paths)."""
    for dummy_run in (True, False):
        assert _plan(_batch(INNER, 1, has_prefill=True), dummy_run=dummy_run) is None
