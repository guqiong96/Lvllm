# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A prefill wrapper must be re-planned for the slice that is about to run.

FlashInfer's ``BatchPrefillWithPagedKVCacheWrapper`` keeps the indptr of the
*last* ``plan()`` it saw and validates it against the rows handed to ``run()``
(``flashinfer/prefill.py``: "q.shape[0] (...) does not match qo_indptr[-1] (...)"). A
super-chunk step builds one metadata per slice before any of them runs, so
planning at build time leaves every slice running against the last slice's
plan: measured 2026-11-11 on qwen3.6 x2 5060Ti, a 7562-token prompt (slices
4096 + 3466) died with "q.shape[0] (4096) does not match qo_indptr[-1] (3466)".

``_record_prefill_plans`` makes the wrapper record what the wrapper was planned with so forward can
re-apply this slice's plan immediately before its run -- which is how sglang
pairs plan()/run() per batch.

No CUDA here: the fake wrapper reproduces exactly the state the real one keeps.
"""

import torch

from vllm.v1.attention.backends.flashinfer import _record_prefill_plans


class FakeWrapper:
    """Keeps the last planned indptr and checks it against run(), like flashinfer."""

    def __init__(self):
        self.planned_last = None
        self.runs = []
        self.attr = "proxied"

    def plan(self, qo_indptr):
        self.planned_last = int(qo_indptr[-1])

    def run(self, q):
        rows = q.size(0)
        if rows != self.planned_last:
            raise ValueError(
                f"q.shape[0] ({rows}) does not match qo_indptr[-1] "
                f"({self.planned_last})"
            )
        self.runs.append(rows)
        return q


def test_each_slice_replans_with_its_own_kwargs():
    wrapper = _record_prefill_plans(FakeWrapper())
    # Build phase: one plan per slice, all before any run. Each metadata keeps
    # the kwargs of its own build (FIPrefill.plan_kwargs).
    wrapper.plan(qo_indptr=torch.tensor([0, 4096]))
    slice0 = wrapper.plan_kwargs
    wrapper.plan(qo_indptr=torch.tensor([0, 3466]))
    # Forward phase: slice 0 replans with slice 0's kwargs, then runs.
    wrapper.plan(**slice0)
    wrapper.run(torch.zeros(4096, 1))
    assert wrapper.runs == [4096], wrapper.runs


def test_control_without_reapply_the_first_slice_still_fails():
    # The bug: same build order, no re-apply -> the 4096-row slice runs against
    # the 3466 plan. If this stopped failing, the test above would prove nothing.
    wrapper = _record_prefill_plans(FakeWrapper())
    wrapper.plan(qo_indptr=torch.tensor([0, 4096]))
    wrapper.plan(qo_indptr=torch.tensor([0, 3466]))
    try:
        wrapper.run(torch.zeros(4096, 1))
    except ValueError as exc:
        assert "does not match" in str(exc), exc
    else:
        raise AssertionError("a stale plan was accepted")


def test_everything_else_is_proxied():
    wrapper = _record_prefill_plans(FakeWrapper())
    assert wrapper.attr == "proxied"
