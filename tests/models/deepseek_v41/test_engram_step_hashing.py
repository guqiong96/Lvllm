# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One Engram hash call per forward, whatever the step's shape (no CUDA).

The n-gram hash reads absolute positions and the runner's per-request lookback,
so it takes the whole step at once. The branch a super-chunk step reached hashed
slice by slice instead -- code no step had run since it was written, and both of
its ways of being wrong showed up one per boot: a name the module never imported
(``NameError: aligned_token_slice``, 2026-12-09 18:38) and an argument list the
hash op never took (``takes 7 positional arguments but 9 were given``, 20:02).

So the contract here is that the step shape changes nothing about the call.
"""

import inspect

import pytest
import torch

from vllm.forward_context import ForwardContext
from vllm.models.deepseek_v41.common.engram import NgramHashState
from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID
from vllm.models.deepseek_v41.nvidia.model import DeepseekV4Model

PREFIX = "language_model.model.layers.0.self_attn.attn"


class Step:
    """SWA metadata of a whole step (or of one slice), as far as the hash reads it."""

    def __init__(self, tokens: int):
        self.query_start_loc = torch.arange(tokens + 1, dtype=torch.int32)
        self.num_actual_tokens = tokens


class Hash:
    """Stands in for ``NgramHashState``, and remembers every call."""

    lookback_depth = 2

    def __init__(self, cache_bound: bool = True):
        self.calls = []
        self._cache_bound = cache_bound

    def ensure_cache(self) -> bool:
        return self._cache_bound

    def dummy_hashes(self, input_ids):
        return input_ids.new_zeros((input_ids.shape[0], 1)), torch.zeros(
            input_ids.shape[0], dtype=torch.bool
        )

    def __call__(
        self,
        input_ids,
        positions,
        query_start_loc,
        dead_mask,
        lookback_token_ids,
        lookback_dead_mask,
    ):
        self.calls.append(
            (
                input_ids,
                positions,
                query_start_loc,
                dead_mask,
                lookback_token_ids,
                lookback_dead_mask,
            )
        )
        return input_ids.reshape(-1, 1).repeat(1, 4)


class FakeSelf:
    engram_swa_prefix = PREFIX
    _engram_step_hashes = DeepseekV4Model._engram_step_hashes
    _engram_step_swa = DeepseekV4Model._engram_step_swa

    def __init__(self, metadata, parent=None, cache_bound: bool = True):
        self.engram_hash = Hash(cache_bound=cache_bound)
        self.ctx = ForwardContext(
            no_compile_layers={},
            attn_metadata=metadata,
            slot_mapping={},
            super_chunk_parent=parent,
        )


def _tokens(total: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Token ``t`` carries the value ``t``, at position ``t``."""
    ids = torch.arange(total, dtype=torch.int64)
    return ids, ids.clone()


def _plain(total: int) -> FakeSelf:
    return FakeSelf({PREFIX: Step(total)})


def test_a_plain_step_is_hashed_once():
    state = _plain(8)
    ids, positions = _tokens(8)
    lookback = torch.arange(4, dtype=torch.int64).reshape(2, 2)
    hashes, mask = state._engram_step_hashes(state.ctx, ids, positions, lookback)
    assert len(state.engram_hash.calls) == 1
    called = state.engram_hash.calls[0]
    assert called[0] is ids and called[1] is positions
    assert called[4] is lookback
    assert hashes.shape[0] == 8 and bool(mask.all())


def test_a_super_chunk_step_is_hashed_once_the_same_way():
    """The step shape must not reach the hash call at all."""
    step = Step(8)
    plain, stepped = (
        FakeSelf({PREFIX: step}),
        FakeSelf({PREFIX: [Step(3), Step(5)]}, parent={PREFIX: step}),
    )
    ids, positions = _tokens(8)
    lookback = torch.arange(4, dtype=torch.int64).reshape(2, 2)
    plain_hashes, _ = plain._engram_step_hashes(
        plain.ctx, ids, positions, lookback
    )
    stepped_hashes, _ = stepped._engram_step_hashes(
        stepped.ctx, ids, positions, lookback
    )
    assert len(stepped.engram_hash.calls) == 1, "a step was hashed slice by slice"
    mine = stepped.engram_hash.calls[0]
    theirs = plain.engram_hash.calls[0]
    for index, label in (
        (0, "input_ids"),
        (1, "positions"),
        (2, "query_start_loc"),
        (4, "lookback_token_ids"),
    ):
        assert mine[index] is theirs[index], (
            f"{label} differs between a plain step and a sliced one"
        )
    for index, label in ((3, "dead_mask"), (5, "lookback_dead_mask")):
        assert torch.equal(mine[index], theirs[index]), (
            f"{label} differs between a plain step and a sliced one"
        )
    assert torch.equal(stepped_hashes, plain_hashes)


def test_a_slice_is_never_the_metadata_a_step_is_hashed_with():
    step = Step(8)
    state = FakeSelf({PREFIX: [Step(3), Step(5)]}, parent={PREFIX: step})
    ids, positions = _tokens(8)
    state._engram_step_hashes(
        state.ctx, ids, positions, torch.arange(4, dtype=torch.int64).reshape(2, 2)
    )
    passed = state.engram_hash.calls[0][2]
    assert passed is step.query_start_loc
    for child in state.ctx.attn_metadata[PREFIX]:
        assert passed is not child.query_start_loc


def test_the_hash_op_is_called_with_its_own_signature():
    step = Step(8)
    state = FakeSelf({PREFIX: [Step(3), Step(5)]}, parent={PREFIX: step})
    ids, positions = _tokens(8)
    state._engram_step_hashes(
        state.ctx, ids, positions, torch.arange(4, dtype=torch.int64).reshape(2, 2)
    )
    signature = inspect.signature(NgramHashState.forward)
    signature.bind(None, *state.engram_hash.calls[0])


def test_a_slice_list_without_the_steps_metadata_is_refused():
    state = FakeSelf({PREFIX: [Step(3), Step(5)]}, parent=None)
    ids, positions = _tokens(8)
    with pytest.raises(ValueError, match="carries none"):
        state._engram_step_hashes(
            state.ctx, ids, positions, torch.arange(4, dtype=torch.int64).reshape(2, 2)
        )


def test_a_step_without_metadata_stays_on_the_dummy_rows():
    """The profile run: the KV cache is unbound, so the rows are dead ones."""
    state = FakeSelf(None, cache_bound=False)
    ids, positions = _tokens(8)
    hashes, mask = state._engram_step_hashes(
        state.ctx, ids, positions, torch.arange(4, dtype=torch.int64).reshape(2, 2)
    )
    assert state.engram_hash.calls == []
    assert hashes.shape == (8, 1) and not bool(mask.any())


def test_a_hash_without_the_runners_lookback_is_refused():
    state = _plain(8)
    ids, positions = _tokens(8)
    with pytest.raises(NotImplementedError, match="lookback_token_ids"):
        state._engram_step_hashes(state.ctx, ids, positions, None)


def test_an_image_sentinel_is_dead_for_the_hash_and_kept_out_of_the_mask():
    state = _plain(8)
    ids, positions = _tokens(8)
    ids[4] = IMAGE_SENTINEL_BASE_ID
    _, mask = state._engram_step_hashes(
        state.ctx, ids, positions, torch.arange(4, dtype=torch.int64).reshape(2, 2)
    )
    dead = state.engram_hash.calls[0][3]
    assert dead.tolist() == [False, False, False, False, True, False, False, False]
    assert (~mask).nonzero().flatten().tolist() == [4]
