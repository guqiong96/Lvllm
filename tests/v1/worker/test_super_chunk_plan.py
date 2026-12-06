# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Super-chunk cut arithmetic and slice narrowing (CPU only).

Mirrors the reference bounds tests in SGLang's
``test/registered/unit/lk_moe/test_super_chunk_bounds.py``: cuts are the union
of every request's own inner grid and every request boundary, a request longer
than the remaining budget is split across children (no child straddles two
requests), and a cut inside a request snaps down to the backend's compression
grid measured from that request's own start.
"""

import ast
import dataclasses
import inspect
import textwrap

import numpy as np
import torch

from vllm.forward_context import (
    ForwardContext,
    slice_forward_context,
    super_chunk_slice_count,
    super_chunk_slice_width,
)
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.worker.gpu.super_chunk_plan import (
    compute_token_bounds,
    narrow_common_attn_metadata,
    plan_from_num_scheduled_tokens,
)


def _assert_cover(bounds, total, inner, cut_align=1):
    assert bounds
    assert bounds[0][0] == 0
    assert bounds[-1][1] == total
    # Snapping a cut down to its ratio grid may widen the previous slice by up
    # to cut_align - 1 rows (the reference documents the same bound).
    limit = inner + (cut_align - 1 if cut_align > 1 else 0)
    for (lo0, hi0), (lo1, hi1) in zip(bounds, bounds[1:]):
        assert hi0 == lo1
        assert lo0 < hi0
        assert hi1 - lo1 <= limit


def _straddles(bounds, seq_lens):
    ends = np.cumsum(seq_lens)
    starts = np.concatenate([[0], ends[:-1]])
    for lo, hi in bounds:
        inside = [i for i in range(len(seq_lens))
                  if starts[i] < hi and ends[i] > lo]
        if len(inside) != 1:
            return (lo, hi)
    return None


def test_two_requests_split_without_straddling():
    seq_lens = [33010, 5000]
    bounds = compute_token_bounds(38010, 1024, seq_lens)
    _assert_cover(bounds, 38010, 1024)
    assert _straddles(bounds, seq_lens) is None
    # the grid cut keeps working inside the long request, and the boundary is
    # a cut of its own
    assert (32768, 33010) in bounds
    assert (33010, 34034) in bounds
    assert (37106, 38010) in bounds
    # 33792 is the next multiple of 1024 on the PACKED axis, which is no
    # sequence's own grid point.
    assert 33792 not in [lo for lo, _ in bounds]


def test_a_request_is_cut_on_its_own_multiples_of_inner():
    inner = 1024
    # Every packing here has a neighbour whose length is not a multiple of
    # inner, so a batch-wide grid would leave seams no sequence owns.
    for seq_lens in ([600, 3000], [200, 6200], [33010, 5000]):
        total = sum(seq_lens)
        bounds = compute_token_bounds(total, inner, seq_lens)
        _assert_cover(bounds, total, inner)
        assert _straddles(bounds, seq_lens) is None
        starts = np.cumsum([0] + list(seq_lens))[:-1]
        for lo, _ in bounds[1:]:
            owner = int(np.searchsorted(starts, lo, side="right")) - 1
            assert (lo - starts[owner]) % inner == 0, (lo, seq_lens)


def test_small_packed_batch_boundary_splits_the_window():
    # The boundary at 900 splits the first window, and the 130 rows after it
    # are already past their own first grid point, so they stay one slice.
    assert compute_token_bounds(1030, 1024, [900, 130]) == ((0, 900), (900, 1030))


def test_single_request_keeps_the_plain_grid():
    bounds = compute_token_bounds(33010, 1024, [33010])
    assert [hi - lo for lo, hi in bounds[:32]] == [1024] * 32
    assert bounds[32] == (32768, 33010)


def test_boundary_on_grid_multiple_has_no_empty_slice():
    bounds = compute_token_bounds(7048, 1024, [2048, 5000])
    _assert_cover(bounds, 7048, 1024)
    assert bounds.count((2048, 3072)) == 1


def test_cut_inside_a_request_snaps_to_its_own_ratio_grid():
    bounds = compute_token_bounds(3002, 1024, [1002, 2000], cut_align=4)
    _assert_cover(bounds, 3002, 1024, cut_align=4)
    starts = [0, 1002]
    for lo, _ in bounds:
        if lo in (0, 1002, 3002):
            continue
        owner = 0 if lo < 1002 else 1
        assert (lo - starts[owner]) % 4 == 0, (lo, starts[owner])


def test_plan_supports_indexing_and_slicing():
    # The plan is iterated and sliced across worker code; both must work so a
    # helper never has to know it is not a plain list.
    plan = plan_from_num_scheduled_tokens([900, 130], 512)
    assert plan[0] == (0, 512)
    assert plan[:2] == plan.bounds[:2]
    assert list(plan)[-1] == plan.bounds[-1]


def test_packing_that_does_not_add_up_raises():
    try:
        compute_token_bounds(100, 64, [40])
    except ValueError as exc:
        assert "does not add up" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def _cm(qlen, ctx, block_width=4):
    qlen = np.asarray(qlen)
    ctx = np.asarray(ctx)
    n = int(qlen.sum())
    qsl = np.concatenate([[0], np.cumsum(qlen)])
    seq = ctx + qlen
    return CommonAttentionMetadata(
        query_start_loc=torch.tensor(qsl),
        query_start_loc_cpu=torch.tensor(qsl),
        seq_lens=torch.tensor(seq),
        num_reqs=len(qlen),
        num_actual_tokens=n,
        max_query_len=int(qlen.max()),
        max_seq_len=int(seq.max()),
        block_table_tensor=torch.arange(len(qlen) * block_width).reshape(
            len(qlen), block_width
        ),
        slot_mapping=torch.arange(n),
        positions=torch.arange(n),
        seq_lens_cpu_upper_bound=torch.tensor(seq),
        is_prefilling=torch.ones(len(qlen), dtype=torch.bool),
        req_idx=np.arange(len(qlen)),
        rswa_prefix_lens=torch.tensor(qlen),
    )


def test_slices_tile_each_request_and_chain_its_prefix():
    qlen = [900, 130]
    prefixes = [64, 0]
    cm = _cm(qlen, prefixes)
    plan = plan_from_num_scheduled_tokens(qlen, 1024)
    windows = {0: [], 1: []}
    for lo, hi in plan:
        m = narrow_common_attn_metadata(cm, lo, hi)
        assert m.positions.tolist() == list(range(lo, hi))
        assert m.slot_mapping.tolist() == list(range(lo, hi))
        assert m.seq_lens_cpu_upper_bound.tolist() == m.seq_lens.tolist()
        for row, req in enumerate(m.req_idx.tolist()):
            before = int(m.seq_lens[row]) - (
                m.query_start_loc_cpu[row + 1].item()
                - m.query_start_loc_cpu[row].item()
            )
            windows[req].append((before, int(m.seq_lens[row])))
    for req, (prefix, length) in enumerate(zip(prefixes, qlen)):
        wins = sorted(windows[req])
        assert wins[0][0] == prefix
        assert wins[-1][1] == prefix + length
        for (_, end), (start, _) in zip(wins, wins[1:]):
            assert end == start


def _cm_with_positions(qlen, ctx):
    """A parent whose positions are each token's own, not its packed index."""
    cm = _cm(qlen, ctx)
    pos = [prefix + i for prefix, length in zip(ctx, qlen) for i in range(int(length))]
    return dataclasses.replace(cm, positions=torch.tensor(pos))


def test_a_request_ropes_the_same_rows_alone_and_beside_a_neighbour():
    qlen, prefix = 3000, 64
    alone = _cm_with_positions([qlen], [prefix])
    packed = _cm_with_positions([600, qlen], [7, prefix])
    alone_plan = plan_from_num_scheduled_tokens([qlen], 1024)
    packed_plan = plan_from_num_scheduled_tokens([600, qlen], 1024)
    # The neighbour's 600 rows must leave this request's windows alone.
    assert [hi - lo for lo, hi in packed_plan[1:]] == [hi - lo for lo, hi in alone_plan]
    for (alo, ahi), (plo, phi) in zip(alone_plan, packed_plan[1:]):
        a = narrow_common_attn_metadata(alone, alo, ahi)
        p = narrow_common_attn_metadata(packed, plo, phi)
        assert a.positions.tolist() == p.positions.tolist()
        assert a.seq_lens.tolist() == p.seq_lens.tolist()


def test_a_child_roping_the_packed_axis_front_fails_the_contract_above():
    packed = _cm_with_positions([600, 3000], [7, 64])
    child = narrow_common_attn_metadata(packed, 1624, 2648)
    from_front = packed.positions[: child.positions.numel()]
    assert from_front.tolist() != child.positions.tolist()


def test_slice_forward_context_cuts_every_layer():
    class Md:
        def __init__(self, n):
            self.num_actual_tokens = n

    meta = {
        "a": [Md(600), Md(424), Md(876)],
        "b": [Md(600), Md(424), Md(876)],
        "single": Md(1900),
    }
    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata=meta,
        slot_mapping={"a": torch.arange(1900), "single": torch.arange(1900)},
    )
    assert super_chunk_slice_count(ctx.attn_metadata) == 3
    assert [super_chunk_slice_width(ctx.attn_metadata, i)
            for i in range(3)] == [600, 424, 876]
    for index, (lo, hi) in enumerate(((0, 600), (600, 1024), (1024, 1900))):
        one = slice_forward_context(ctx, index, ["a"])
        assert one.attn_metadata["a"] is meta["a"][index]
        assert one.attn_metadata["single"] is meta["single"]
        assert one.slot_mapping["a"].tolist() == list(range(lo, hi))


def test_layer_disagreement_raises():
    class Md:
        def __init__(self, n):
            self.num_actual_tokens = n

    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata={"a": [Md(3), Md(4)], "b": [Md(3), Md(5)]},
        slot_mapping={},
    )
    try:
        slice_forward_context(ctx, 0, ["a", "b"])
    except ValueError as exc:
        assert "disagrees across" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_the_narrow_names_every_field_of_the_common_metadata():
    """replace() carries whatever this function does not name, so a field added
    to CommonAttentionMetadata later reaches every slice with the step's value:
    the quiet way a child ends up addressed by the parent's axes."""
    named: set[str] = set()
    source = textwrap.dedent(inspect.getsource(narrow_common_attn_metadata))
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "replace":
            assert all(k.arg for k in node.keywords), "replace(**kwargs) hides names"
            named |= {k.arg for k in node.keywords if k.arg}
    fields = {f.name for f in dataclasses.fields(CommonAttentionMetadata)}
    # Control: the sweep reports the names it actually found, so a narrow that
    # stopped calling replace() at all cannot pass this.
    assert {"slot_mapping", "seq_lens", "positions"} <= named
    assert fields - named == set(), (
        f"{sorted(fields - named)} reach a slice unchanged: narrow them here or "
        "say in this function why they are step-wide"
    )
