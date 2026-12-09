# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What a slice of a super-chunk step is hashed with (no CUDA, no model).

The walk that hashes a super-chunk step slice by slice was live code that could
not run: the model state never forwarded the step's plan (see
``test_super_chunk_plan_forwarding.py``), and the body named a helper the module
had never imported -- measured 2026-12-09 on DeepSeek-V4.1-Flash / 2x3090, the
first banded step died with ``NameError: name 'aligned_token_slice' is not
defined``. So this runs the walk itself and checks every argument of every hash
call, including which step rows a slice's lookback window reads.
"""

import pytest
import torch

from vllm.forward_context import ForwardContext
from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID
from vllm.models.deepseek_v41.nvidia.model import DeepseekV4Model

PREFIX = "model.layers.0.self_attn.attn"


class Slice:
    """One slice's SWA metadata, as far as the hash walk reads it."""

    def __init__(self, num_actual_tokens: int):
        self.num_actual_tokens = num_actual_tokens
        # What a builder would report for a slice of this step: the empty request
        # belongs to no slice, so each of these holds one of them.
        self.num_decodes = 0
        self.num_prefills = 1
        self.query_start_loc = torch.arange(num_actual_tokens + 1, dtype=torch.int32)
        self.slot_mapping = torch.arange(num_actual_tokens, dtype=torch.int64)
        self.block_table = torch.zeros(1, 4, dtype=torch.int32)


class Hash:
    """The hash op: returns its own tokens, so the walk's order is checkable."""

    use_slot_cache = False
    lookback_depth = 2

    def __init__(self):
        self.calls = []

    def __call__(
        self,
        ids,
        positions,
        query_starts,
        dead,
        lookback,
        lookback_dead,
        slots,
        block_table,
    ):
        self.calls.append(
            {
                "ids": ids.tolist(),
                "positions": positions.tolist(),
                "dead": dead.tolist(),
                "lookback": lookback.flatten().tolist(),
                "lookback_rows": lookback.shape[0],
            }
        )
        return ids.reshape(-1, 1).repeat(1, 4)


class FakeSelf:
    engram_swa_prefix = PREFIX
    _engram_hashes_for_slices = DeepseekV4Model._engram_hashes_for_slices

    def __init__(self, slices, query_starts_cpu):
        self.engram_hash = Hash()
        self.slices = slices
        parent = {PREFIX: type("Step", (), {"query_start_loc_cpu": query_starts_cpu})()}
        self.ctx = ForwardContext(
            no_compile_layers={},
            attn_metadata={PREFIX: slices},
            slot_mapping={PREFIX: None},
            super_chunk_parent=parent,
        )


def _step(widths, query_starts_cpu, slices=None):
    """A step of ``sum(widths)`` tokens, where token ``t`` carries the value ``t``."""
    total = sum(widths)
    state = FakeSelf(
        slices if slices is not None else [Slice(w) for w in widths],
        torch.tensor(query_starts_cpu, dtype=torch.int32),
    )
    state.input_ids = torch.arange(total, dtype=torch.int64)
    state.positions = torch.arange(total, dtype=torch.int64)
    return state


def _run(state, lookback):
    return state._engram_hashes_for_slices(
        state.ctx,
        state.slices,
        state.input_ids,
        state.positions,
        lookback,
    )


def test_each_slice_is_hashed_with_its_own_tokens():
    state = _step([3, 5], [0, 3, 8])
    hashes, mask = _run(state, torch.arange(4, dtype=torch.int64).reshape(2, 2))
    assert [c["ids"] for c in state.engram_hash.calls] == [
        [0, 1, 2],
        [3, 4, 5, 6, 7],
    ]
    assert [c["positions"] for c in state.engram_hash.calls] == [
        [0, 1, 2],
        [3, 4, 5, 6, 7],
    ]
    assert hashes[:, 0].tolist() == list(range(8)), "the walk lost or reordered tokens"
    assert mask.shape[0] == 8 and bool(mask.all())


def test_a_slice_reads_the_step_rows_of_its_own_requests():
    """The row rule, not a running count: no slice holds the empty request."""
    # Requests of 3, 0 and 5 tokens, cut after token 3: slice 1 is the step's
    # request 2, so its lookback window is the step's row 2.
    state = _step([3, 5], [0, 3, 3, 8])
    _run(state, torch.tensor([[10], [11], [12]], dtype=torch.int64))
    assert [c["lookback"] for c in state.engram_hash.calls] == [[10], [12]], (
        "a slice was handed lookback rows counted along the walk instead of the "
        "step rows of its own requests"
    )


def test_a_walk_without_lookback_ids_fills_the_slices_request_rows():
    class SlotCacheHash(Hash):
        use_slot_cache = True

    state = _step([3, 5], [0, 3, 3, 8])
    state.engram_hash = SlotCacheHash()
    hashes, _ = _run(state, None)
    assert [c["lookback_rows"] for c in state.engram_hash.calls] == [1, 1]
    assert hashes.shape[0] == 8


def test_a_walk_that_misses_tokens_is_refused():
    """A slice list narrower than the token axis must not hash a short step."""
    state = _step([3, 5], [0, 3, 8], slices=[Slice(3)])
    with pytest.raises(ValueError, match="cover"):
        _run(state, torch.arange(4, dtype=torch.int64).reshape(2, 2))


def test_a_step_without_its_metadata_is_refused():
    state = _step([3, 5], [0, 3, 8])
    state.ctx.super_chunk_parent = {}
    with pytest.raises(ValueError, match="carries none"):
        _run(state, torch.arange(4, dtype=torch.int64).reshape(2, 2))


def test_an_image_sentinel_stays_dead_for_its_slice():
    state = _step([3, 5], [0, 3, 8])
    state.input_ids[4] = IMAGE_SENTINEL_BASE_ID
    _, mask = _run(state, torch.arange(4, dtype=torch.int64).reshape(2, 2))
    assert [c["dead"] for c in state.engram_hash.calls] == [
        [False, False, False],
        [False, True, False, False, False],
    ]
    assert (~mask).nonzero().flatten().tolist() == [4]
