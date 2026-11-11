# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MLA up-projection workspace is a chunk of context, not the context.

``_compute_prefill_context`` walks the context in pieces of
``chunked_prefill_workspace_size`` tokens, so that number bounds a transient, not
a result: a smaller piece costs more passes. The historical constant was 64k
tokens, and at a 320-wide MLA head that single allocation is ~2.8 GiB -- measured
2026-11-12 on DeepSeek-V4.1 x2 5060Ti, the profile peak came out at 4.47 GiB and
the 262144-token context had -0.84 GiB of room.

The ceiling now follows the engine's own step budget, with a floor so a small
step does not serialise into uselessly many passes.
"""

from vllm.model_executor.layers.attention.mla_attention import (
    mla_workspace_ceiling,
)


def test_the_ceiling_follows_the_step_budget():
    # A 1k-inner engine does not need 64k tokens of up-projected context.
    assert mla_workspace_ceiling(
        max_num_batched_tokens=1024, max_num_seqs=2, block_size=64
    ) == 1024
    # A wide-step engine keeps room for its whole step.
    assert mla_workspace_ceiling(
        max_num_batched_tokens=32768, max_num_seqs=2, block_size=16
    ) == 32768


def test_the_historical_64k_cap_is_still_the_ceiling():
    # Control: the ceiling must never exceed the old constant, so a large step
    # cannot reintroduce the 2.8 GiB allocation.
    assert mla_workspace_ceiling(
        max_num_batched_tokens=262144, max_num_seqs=4, block_size=64
    ) == 64 * 1024


def test_block_alignment_keeps_a_tiny_step_from_one_token_passes():
    # Control: a tiny step still gets whole pages, not one-token passes.
    assert mla_workspace_ceiling(
        max_num_batched_tokens=1, max_num_seqs=2, block_size=64
    ) == 512
