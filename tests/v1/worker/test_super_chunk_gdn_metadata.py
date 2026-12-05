# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What each super-chunk slice tells a recurrent layer (CPU only).

The recurrent (GDN) state chains across slices: slice i must be told that it
starts at token ``i * inner`` with the state slice i-1 left behind. Everything
that encodes this lives in metadata, so it can be checked without CUDA:

  * the narrowed ``CommonAttentionMetadata`` -- ``num_actual_tokens``,
    ``seq_lens`` and ``query_start_loc`` must describe the slice, not the step;
  * the mamba prefill-checkpoint offsets must advance with the slice.

Measured 2026-11-13 on Qwen3.8 / 2x3090: a 3520-token prompt is preflighted in
two steps (3200 + 320) and prompt-logprobs came back NaN from row 1024 on, i.e.
the second slice of the first step. These tests pin the metadata that the second
slice is handed so a regression names the field instead of surfacing as NaN in a
service log.
"""

import numpy as np
import torch

from vllm.v1.worker.gpu.super_chunk_plan import (
    narrow_common_attn_metadata,
    plan_from_num_scheduled_tokens,
)
from vllm.v1.worker.gpu.super_chunk_plan import SuperChunkPlan  # noqa: F401
from tests.v1.worker.test_super_chunk_plan import _cm

INNER = 1024
PROMPT = 3520  # 3 * inner + 448, the shape that failed


def _slices(num_tokens, inner=INNER):
    plan = plan_from_num_scheduled_tokens([num_tokens], inner, cut_align=1)
    return [(lo, hi) for lo, hi in plan]


def test_the_plan_covers_the_prompt_exactly():
    slices = _slices(PROMPT)
    assert [hi - lo for lo, hi in slices] == [1024, 1024, 1024, 448]
    assert slices[0][0] == 0 and slices[-1][1] == PROMPT


def test_each_slice_reports_its_own_rows_and_position():
    cm = _cm([PROMPT], [0])
    offset = 0
    for lo, hi in _slices(PROMPT):
        m = narrow_common_attn_metadata(cm, lo, hi)
        assert m.num_actual_tokens == hi - lo
        # The slice attends to its own end of the prompt, not the prompt's.
        assert m.seq_lens.tolist() == [hi]
        assert m.query_start_loc.tolist() == [0, hi - lo]
        # Positions are absolute: slice 2 starts at 2048, not 0.
        assert m.positions.tolist() == list(range(lo, hi))
        assert m.slot_mapping.tolist() == list(range(lo, hi))
        offset += hi - lo
    assert offset == PROMPT


def test_a_later_slice_says_it_has_an_initial_state():
    """Slice 0 starts cold; every later slice must inherit the state its
    predecessor left, which the builder derives from the narrowed metadata."""
    cm = _cm([PROMPT], [0])
    has_initial = []
    for lo, hi in _slices(PROMPT):
        m = narrow_common_attn_metadata(cm, lo, hi)
        # Same derivation the GDN builder uses: ctx = seq_len - query_len.
        ctx = int(m.seq_lens[0]) - int(m.num_actual_tokens)
        has_initial.append(ctx > 0)
    assert has_initial == [False, True, True, True], has_initial


def test_a_slice_keeps_only_the_checkpoints_inside_its_own_piece():
    """The scheduler plans one checkpoint per request against the step's query
    start; a slice reads offsets off its own first row, so an unconverted pair
    would store a window at rows this slice never ran -- and into another
    request's block."""
    # 600 + 3000 + 300 rows: the middle request is cut by every boundary, the
    # first and last fit inside one slice each.
    cm = _cm([600, 3000, 300], [0, 0, 0]).replace(
        mamba_prefill_checkpoints={0: (512, 40), 1: (2000, 41), 2: (256, 42)},
    )
    got = []
    for lo, hi in _slices(3900):
        m = narrow_common_attn_metadata(cm, lo, hi)
        got.append((dict(m.mamba_prefill_checkpoints or {}), m.req_idx.tolist()))
    assert got == [
        ({0: (512, 40)}, [0, 1]),
        # The middle slices hold no checkpoint of their own: nothing to export.
        ({}, [1]),
        ({0: (552, 41)}, [1]),
        ({1: (256, 42)}, [1, 2]),
    ], got
    # Control: a child that simply kept the step's map would pass nothing here,
    # because those keys and offsets address the step, not this slice.
    assert got[2][0] != cm.mamba_prefill_checkpoints


def test_the_whole_step_keeps_every_checkpoint_where_the_scheduler_put_it():
    """Control for the conversion above: narrowing to the whole batch is the
    identity, so the slice case cannot pass by dropping everything."""
    cm = _cm([600, 3000, 300], [0, 0, 0]).replace(
        mamba_prefill_checkpoints={0: (512, 40), 1: (2000, 41), 2: (256, 42)},
    )
    m = narrow_common_attn_metadata(cm, 0, 3900)
    assert m.mamba_prefill_checkpoints == cm.mamba_prefill_checkpoints


def test_a_slice_never_reports_more_rows_than_it_has():
    """Control: a widened slice would make the layer read rows it was not given.
    Comparing against the wrong expectation must fail, which is what makes the
    assertions above meaningful."""
    cm = _cm([PROMPT], [0])
    m = narrow_common_attn_metadata(cm, 1024, 2048)
    assert m.num_actual_tokens == 1024
    assert m.num_actual_tokens != PROMPT
