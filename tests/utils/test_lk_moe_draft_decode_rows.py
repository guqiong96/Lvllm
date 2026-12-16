# SPDX-License-Identifier: Apache-2.0
"""A draft layer sizes its rows by the draft step, not the target's verify (no GPU).

The pool covers a decode batch when `real_tokens <= cap` with
`real_tokens = bs / rows_per_token`, and the draft's `rows_per_token` is the
width a DRAFT step carries per request.  Reading the target's verify width
(1 + num_speculative_tokens) there never divides the draft's bs: every draft
batch looked like bs real tokens, the pool refused it forever, and every draft
expert ran on the host -- while lk_moe's own coverage rule
(`qlen == real_tokens * rows_per_token`) would have covered the same batch.
"""

import types

import pytest

import vllm.model_executor.layers.fused_moe.routed_experts as routed_experts


def cfg(spec):
    return types.SimpleNamespace(speculative_config=spec)


SPEC = types.SimpleNamespace(
    num_speculative_tokens=5,
    speculator_config=types.SimpleNamespace(num_query_tokens=5),
)
DRAFT_BS = (5, 10)
CAP = 2


def test_no_spec_and_a_zero_token_count_ask_for_one_row():
    assert routed_experts.lk_decode_rows_per_req(cfg(None), "main") == 1
    zero = types.SimpleNamespace(num_speculative_tokens=0)
    assert routed_experts.lk_decode_rows_per_req(cfg(zero), "main") == 1


def test_the_main_stack_keeps_the_verify_width():
    assert routed_experts.lk_decode_rows_per_req(cfg(SPEC), "main") == 6


def test_the_draft_layer_uses_the_draft_step_width_not_the_verify_width():
    """The regression: 6 does not divide the dspark draft's bs (one query per
    block position), so its batches never covered; 5 does."""
    assert routed_experts.lk_decode_rows_per_req(cfg(SPEC), "dspark") == 5
    # Control: the verify width really does fail to divide these batch sizes,
    # so the assertion above is what makes the draft cover, not a free pass.
    for bs in DRAFT_BS:
        assert bs % 6 != 0
        assert bs % 5 == 0


def test_the_draft_batches_cover_at_the_shared_capacity():
    """Covered is `bs / rpt <= CAP`, the same expression _cpu_decode evaluates.

    CAP here is the shared concurrency cap the buffers were sized from; with
    the draft width every captured draft shape fits, with the verify width none
    of them would (their real_tokens would BE bs).
    """
    rpt = routed_experts.lk_decode_rows_per_req(cfg(SPEC), "dspark")
    for bs in DRAFT_BS:
        real = bs // rpt
        assert real == bs // 5 and real <= CAP

    def real_as_the_decode_sees(bs, width):
        return bs // width if bs % width == 0 else bs

    verify_width = routed_experts.lk_decode_rows_per_req(cfg(SPEC), "main")
    assert all(real_as_the_decode_sees(bs, verify_width) > CAP
               for bs in DRAFT_BS)
