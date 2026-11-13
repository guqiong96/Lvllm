# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Every attention group must hand out its whole-step metadata.

A super-chunk step builds one metadata per slice, and a component that must see
the whole batch (a convolution over the residual stream, a recurrent layer's
state handover) asks for the whole-step one through
``ForwardContext.super_chunk_parent``. `AttentionGroup.build_metadata` used to
record that parent only on the "builder has a registered child view" branch and
return a bare list everywhere else, so such a component found nothing and
silently fell back to the slice walk -- which is how qwen38_tp2_3090 kept
producing NaN from the inner-width boundary on while the fix that made a
component "run whole" did nothing at all (2026-11-13).

The test drives the real `build_metadata` with a stub builder: the point is the
shape of what comes back, not the metadata's contents.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.gpu.super_chunk_plan import SuperChunkPlan, compute_token_bounds
from vllm.v1.worker.utils import AttentionGroup

INNER = 1024
TOTAL = 3520


class _StubBuilder:
    """Records the batch it was asked to build for."""

    def __init__(self, spec):
        self.kv_cache_spec = spec
        self.supports_update_block_table = False
        self.calls: list[int] = []

    def build(self, common_prefix_len, common_attn_metadata, **kwargs):
        self.calls.append(int(common_attn_metadata.num_actual_tokens))
        return ("meta", int(common_attn_metadata.num_actual_tokens))


class _StubBackend:
    pass


def _common(total: int) -> CommonAttentionMetadata:
    qsl = torch.tensor([0, total], dtype=torch.int32)
    return CommonAttentionMetadata(
        query_start_loc=qsl,
        query_start_loc_cpu=qsl,
        seq_lens=torch.tensor([total], dtype=torch.int32),
        seq_lens_cpu_upper_bound=None,
        max_seq_len=total,
        num_reqs=1,
        num_actual_tokens=total,
        max_query_len=total,
        block_table_tensor=torch.zeros(1, 8, dtype=torch.int32),
        slot_mapping=torch.zeros(total, dtype=torch.int64),
        causal=True,
        positions=None,
        is_prefilling=torch.tensor([True]),
        mm_req_doc_ranges=None,
        rswa_prefix_lens=None,
    )


def _group(spec, builder) -> AttentionGroup:
    return AttentionGroup(
        backend=_StubBackend,
        layer_names=["layer.0"],
        kv_cache_spec=spec,
        kv_cache_group_id=0,
        metadata_builders=[builder],
    )


def test_a_plain_group_still_gets_a_whole_step_parent():
    """Mamba-style groups (no child view) were the ones returning a bare list."""
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16
    )
    builder = _StubBuilder(spec)
    group = _group(spec, builder)
    cm = _common(TOTAL)
    plan = SuperChunkPlan(
        inner=INNER, num_tokens=TOTAL, bounds=compute_token_bounds(TOTAL, INNER, [TOTAL])
    )

    children = group.build_metadata(cm, 0, plan=plan)

    widths = [hi - lo for lo, hi in plan]
    assert widths == [1024, 1024, 1024, 448]
    # One metadata per slice ...
    assert [c[1] for c in children] == widths
    # ... plus a parent built from the whole step, which is what a component
    # that must see the whole batch resumes on.
    assert getattr(children, "parent", None) is not None
    assert children.parent[1] == TOTAL, children.parent
    # The parent is the last build, and it is the un-narrowed batch.
    assert builder.calls[-1] == TOTAL
    assert sum(builder.calls[:-1]) == TOTAL


def test_without_a_plan_there_is_no_parent():
    """Control: a plain step must not pay for a second build."""
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16
    )
    builder = _StubBuilder(spec)
    group = _group(spec, builder)
    meta = group.build_metadata(_common(TOTAL), 0)
    assert builder.calls == [TOTAL]
    assert not hasattr(meta, "parent")
