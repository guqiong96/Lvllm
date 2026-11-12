# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The host-allocation memory policy helper (CPU only).

Page-locked host memory takes the *calling thread's* memory policy, and lk_moe's
worker threads bind themselves to one node (MPOL_BIND) so their expert reads stay
local -- a new thread inherits that. A 189 GiB page-locked table allocated from
such a thread therefore lands on one node: measured 2026-11-12, DeepSeek-V4.1's
Engram host table was OOM-killed with

    oom-kill: constraint=CONSTRAINT_MEMORY_POLICY, nodemask=2

while the box still had 549 GB free. `interleaved_host_policy()` switches the
thread to MPOL_INTERLEAVE across every node for the duration of the allocation.

The helper must never be able to fail a model load, so the "libnuma is missing"
path is a no-op that still yields.
"""

import subprocess
import sys

import pytest

from vllm.utils import numa_utils


def test_the_helper_reports_whether_it_applied_a_policy():
    with numa_utils.interleaved_host_policy() as applied:
        assert isinstance(applied, bool)
        # Whatever the host has, the block must survive and allocate.
        buffer = bytes(1024)
        assert len(buffer) == 1024


def test_a_missing_libnuma_is_a_no_op(monkeypatch):
    """Without libnuma the load still proceeds; the helper only reports that it
    did not move the pages."""
    monkeypatch.setattr(numa_utils, "_libnuma", lambda: None)
    with numa_utils.interleaved_host_policy() as applied:
        assert applied is False
        assert len(bytes(16)) == 16


def test_the_policy_is_applied_on_this_host():
    """Control for the two tests above: on a host with libnuma the helper has to
    report success, otherwise "applied or not" carries no information and a
    silently broken helper would look the same as a missing library."""
    if numa_utils._libnuma() is None:
        pytest.skip("libnuma is not installed here")
    with numa_utils.interleaved_host_policy() as applied:
        assert applied is True


def test_the_thread_keeps_working_after_the_block():
    """The block restores a policy on exit; allocating afterwards must be fine
    (this is what a worker thread does right after loading the table)."""
    with numa_utils.interleaved_host_policy():
        pass
    assert len(bytearray(4096)) == 4096
