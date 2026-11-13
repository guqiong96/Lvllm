# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which grid a Mamba group slices a super-chunk prefill on (CPU only).

The block grid exists for one reason: a prefill checkpoint may only be exported
at a block boundary that is at least one block in from the step start and
strictly inside the chunk, so the slices must be whole blocks (two per slice).

When the spec cannot export checkpoints that reason is void, and slicing on the
block grid actively breaks the chain: the next slice arrives with ``init=True``
and resumes from a state nothing wrote. Measured 2026-11-12 on Qwen3.8 / 2x3090
(bugs/2026-11-12_superchunk-last-slice-nan-logits.md): prompts wider than one
slice came back with every row of the second slice NaN.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.worker.gpu.super_chunk_plan import (
    mamba_slice_bounds,
    plan_from_num_scheduled_tokens,
)

BLOCK = 1600  # Qwen3.8's Mamba block, as in the field log
INNER = 1024  # --max-num-batched-tokens


def _cm(num_tokens: int):
    return SimpleNamespace(
        num_actual_tokens=num_tokens,
        query_start_loc_cpu=torch.tensor([0, num_tokens], dtype=torch.int32),
    )


def _spec(blocks: int):
    return SimpleNamespace(block_size=BLOCK, num_prefill_checkpoint_blocks=blocks)


def test_without_checkpoint_blocks_the_common_plan_is_used():
    """No exporter -> no reason to slice on the block grid."""
    plan = plan_from_num_scheduled_tokens([6400], INNER, cut_align=4)
    bounds = mamba_slice_bounds(plan, _cm(6400), _spec(0))
    assert bounds is plan
    assert [h - l for l, h in bounds] == [1024] * 6 + [256]


def test_checkpoint_blocks_do_not_widen_the_loop():
    """The loop unit is `inner` for every component, checkpoints or not.

    A super-chunk exists so lk_moe sees the whole SUB_M batch while everything
    else materializes one inner-sized window at a time. Letting the checkpoint
    rule widen the loop put a 2-block GDN call where three inner ones belong,
    which is the deviation this pins shut.
    """
    plan = plan_from_num_scheduled_tokens([6400], INNER, cut_align=4)
    bounds = mamba_slice_bounds(plan, _cm(6400), _spec(1))
    assert [h - l for l, h in bounds] == [1024] * 6 + [256], bounds


def test_the_loop_grid_never_depends_on_checkpoint_capability():
    """Control for the fix: whether a checkpoint can be exported must not change
    how wide a kernel call may be. If these two ever diverge, the checkpoint
    rule has leaked back into the loop width -- which is exactly what put a
    2-block GDN call where three inner ones belong."""
    plan = plan_from_num_scheduled_tokens([6400], INNER, cut_align=4)
    without = mamba_slice_bounds(plan, _cm(6400), _spec(0))
    with_ckpt = mamba_slice_bounds(plan, _cm(6400), _spec(1))
    assert [h - l for l, h in without] == [h - l for l, h in with_ckpt]
    # ... and it is still the inner grid, not one wide call.
    assert all(h - l <= INNER for l, h in with_ckpt)


@pytest.mark.parametrize("blocks", [0, None])
def test_a_spec_without_the_attribute_behaves_like_no_checkpoints(blocks):
    plan = plan_from_num_scheduled_tokens([3200], INNER, cut_align=4)
    spec = SimpleNamespace(block_size=BLOCK)
    if blocks is not None:
        spec.num_prefill_checkpoint_blocks = blocks
    assert mamba_slice_bounds(plan, _cm(3200), spec) is plan


def test_a_profile_run_has_no_plan():
    """attn_metadata is None while the KV cache is being sized; asking it for a
    plan is how GLM-5.3's boot died (2026-11-13)."""
    from vllm.v1.worker.gpu.super_chunk_plan import slice_count_of

    assert slice_count_of(None, "layer") is None
    # A plain batch: one metadata per layer, not a list.
    assert slice_count_of({"layer": object()}, "layer") is None
    # A super-chunk step: one metadata per slice.
    assert slice_count_of({"layer": [object()] * 7}, "layer") == 7
    # Absent layer is a plain step too.
    assert slice_count_of({"other": [object()] * 2}, "layer") is None


def test_slice_count_is_not_a_no_op():
    """Control: the two shapes must be distinguishable, otherwise a helper that
    always returned None would pass the profile-run case above."""
    from vllm.v1.worker.gpu.super_chunk_plan import slice_count_of

    assert slice_count_of({"layer": [object()] * 3}, "layer") != slice_count_of(
        {"layer": object()}, "layer"
    )
