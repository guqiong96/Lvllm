# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One super-chunk step must hand every slice the same state block.

A step runs its prefill as several slices, and in ``mamba_cache_mode=align``
the state column is a function of *sequence length*: `mamba_get_block_table_tensor`
maps a seq_len to the column that length needs. The pre-copy that migrates the
state into that column runs once per step, before the forward
(`MambaHybridModelState.preprocess_state`).

So a slice that derives its own column reads a block nothing has written in
this step. The runner prevents that by computing the column once per step
(`compute_aligned_state_indices`) and hanging it on the builder; the builder
uses it whenever it is set.

That is the whole content of this file: the metadata chain, not the numbers.
The numeric guarantee -- that a chained prefill is element-wise identical to
one wide call -- is measured at the kernel level by
``test_gdn_prefill_chain_oracle.py``, against a float64 reference.

Run: python -m pytest tests/kernels/mamba/test_gdn_slice_state_chain.py
"""

from __future__ import annotations

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("needs a CUDA device", allow_module_level=True)

from tests.v1.attention.utils import (  # noqa: E402
    BatchSpec,
    create_common_attn_metadata,
)
from vllm.config import set_current_vllm_config  # noqa: E402
from vllm.v1.attention.backends.gdn_attn import (  # noqa: E402
    GDNAttentionMetadataBuilder,
)
from vllm.v1.kv_cache_interface import MambaSpec  # noqa: E402
from vllm.v1.worker.gpu.super_chunk_plan import (  # noqa: E402
    SuperChunkPlan,
    compute_token_bounds,
    narrow_common_attn_metadata,
)

BLOCK_SIZE = 16
PREFIX = "model.layers.0.linear_attn"
INNER = 1024
SERVICE_TOTAL = 3520  # 1024 / 1024 / 1024 / 448


def _make_vllm_config():
    from tests.v1.attention.utils import create_vllm_config

    return create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B",
        block_size=BLOCK_SIZE,
        hf_config_override={"linear_key_head_dim": 128},
    )


def _builder(vllm_config, device):
    return GDNAttentionMetadataBuilder(
        # The builder annotates this as AttentionSpec but asserts MambaSpec.
        kv_cache_spec=MambaSpec(
            block_size=BLOCK_SIZE, shapes=((16, 64),), dtypes=(torch.float16,)
        ),
        layer_names=[PREFIX],
        vllm_config=vllm_config,
        device=device,
    )


def _service_chain(builder, total, device):
    """The metadata a super-chunk step really hands the GDN layer.

    GDN has no registered child view, so `AttentionGroup.build_metadata` narrows
    the step's CommonAttentionMetadata per plan slice and calls the builder on
    each. Building the chain any other way would test a path the service never
    runs.
    """
    batch = BatchSpec(seq_lens=[total], query_lens=[total])
    common = create_common_attn_metadata(
        batch, BLOCK_SIZE, device, arange_block_indices=True
    )
    plan = SuperChunkPlan(
        inner=INNER,
        num_tokens=total,
        bounds=compute_token_bounds(total, INNER, [total]),
    )
    metas = []
    for lo, hi in plan:
        narrowed = narrow_common_attn_metadata(common, lo, hi)
        metas.append(
            builder.build(common_prefix_len=0, common_attn_metadata=narrowed)
        )
    return plan, common, metas


def test_slices_are_self_contained_batches():
    """Each slice is a mini-batch whose context is everything before it."""
    device = torch.device("cuda")
    torch.manual_seed(0)
    vllm_config = _make_vllm_config()
    builder = _builder(vllm_config, device)

    with set_current_vllm_config(vllm_config):
        plan, _, metas = _service_chain(builder, SERVICE_TOTAL, device)

    assert [hi - lo for lo, hi in plan] == [1024, 1024, 1024, 448]
    # cu_seqlens carries only this slice's own tokens...
    assert [int(m.prefill_query_start_loc[-1]) for m in metas] == [1024, 1024, 1024, 448]
    # ... the FLA chunk grid is that same slice's own grid, never the step's.
    # A backend whose chunk kernel reads cu_seqlens directly builds no grid, so
    # there is nothing slice-wide left to inherit either.
    if builder.gdn_prefill_backend == "flashinfer":
        assert [m.chunk_indices for m in metas] == [None] * len(metas)
    else:
        assert [m.chunk_indices.shape[0] for m in metas] == [16, 16, 16, 7]
    # The context is what makes slice c+1 resume slice c.
    assert [bool(m.prefill_has_initial_state[0]) for m in metas] == [
        False, True, True, True,
    ]


def test_one_step_must_share_one_state_block():
    """Control for the invariant the runner maintains, measured on metadata.

    With the step's aligned column, all slices agree. Without it the builder
    derives a column per slice from that slice's own seq_len and they drift --
    which is why the runner computes it once. Both halves are asserted so the
    control cannot go vacuous.
    """
    device = torch.device("cuda")
    torch.manual_seed(0)
    vllm_config = _make_vllm_config()
    builder = _builder(vllm_config, device)

    with set_current_vllm_config(vllm_config):
        # What a narrowed slice derives on its own.
        _, _, drifted = _service_chain(builder, SERVICE_TOTAL, device)
        builder.mamba_aligned_state_indices = torch.zeros(
            1, 1, 1 + builder.num_speculative_blocks,
            dtype=torch.int32, device=device,
        )
        _, _, shared = _service_chain(builder, SERVICE_TOTAL, device)

    own = [int(m.prefill_state_indices.flatten()[0]) for m in drifted]
    same = [int(m.prefill_state_indices.flatten()[0]) for m in shared]
    assert len(set(own)) > 1, (
        f"the fallback no longer drifts ({own}); this control is now vacuous"
    )
    assert len(set(same)) == 1, same
