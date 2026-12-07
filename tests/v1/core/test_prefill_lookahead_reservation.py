# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill lookahead reservation must never cost a step its only progress.

A step that schedules zero tokens while requests wait is a livelock: the
scheduler sleeps 1 ms and asks again, with num_computed_tokens unchanged. The
reservation is the one place that shrinks a chunk for a reason unrelated to the
budget, so its two ends are pinned here: it is a no-op for a drafter that reads
one token ahead (DSpark), and where it does apply it must shorten a chunk
without emptying it.
"""

from types import SimpleNamespace

import pytest

from vllm.v1.core.sched.scheduler import Scheduler



class _Req:
    def __init__(self, num_tokens: int, num_computed_tokens: int):
        self.num_tokens = num_tokens
        self.num_computed_tokens = num_computed_tokens


def _reserve(lookahead: int, num_tokens: int, computed: int, requested: int) -> int:
    sched = SimpleNamespace(num_prefill_lookahead=lookahead)
    return Scheduler._reserve_prefill_lookahead(
        sched, _Req(num_tokens, computed), computed, requested
    )


def test_a_one_token_drafter_leaves_the_chunk_alone():
    """DSpark reads a single token ahead, so `0 < remaining < 1` has no integer
    solution and the reservation cannot shrink anything."""
    for total in range(1, 2049):
        for requested in {1, 100, total}:
            if requested > total:
                continue
            got = _reserve(1, total, 0, requested)
            assert got == requested, (total, requested, got)


@pytest.mark.parametrize(
    "total,requested,expected",
    [
        # The control that must FAIL if the reservation stops running: with a
        # 6-token runway, stopping 3 short of the end is not allowed.
        (100, 97, 94),
        # Leaving exactly the runway is fine.
        (100, 94, 94),
        # Finishing the prompt is always allowed.
        (100, 100, 100),
    ],
)
def test_a_wider_runway_shortens_the_chunk_without_emptying_it(
    total, requested, expected
):
    assert _reserve(6, total, 0, requested) == expected


def test_the_reservation_never_returns_a_zero_chunk_that_still_has_work():
    """The livelock shape: 0 rows scheduled while rows remain. With a budget at
    least as wide as the runway, that must be unreachable."""
    for lookahead in (0, 1, 5, 6, 32):
        for total in range(1, 512):
            for budget in (64, 1024, 16384):
                if budget < lookahead:
                    continue
                got = _reserve(lookahead, total, 0, min(budget, total))
                assert got > 0, (lookahead, total, budget)
