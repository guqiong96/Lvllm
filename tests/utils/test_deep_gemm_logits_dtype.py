# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``logits_dtype`` on a DeepGEMM that predates it (CPU only).

The MQA-logits kernels gained a ``logits_dtype`` argument after the DeepGEMM
this checkout uses was built, so the callers in this file pass a keyword the
installed kernels reject. DeepSeek-V4-Flash 0731 showed it on 2026-11-12: the
first prefill died with "'fp8_fp4_paged_mqa_logits() got an unexpected keyword
argument 'logits_dtype'".
"""

import inspect

import pytest
import torch

from vllm.utils import deep_gemm as dg
from vllm.utils.deep_gemm import _adapt_logits_dtype_support


class _NewKernel:
    """A kernel that already understands logits_dtype."""

    def __call__(self, x, *, logits_dtype=torch.float32):
        return x.to(logits_dtype)


class _OldKernel:
    """A kernel with one output dtype and no such parameter."""

    def __call__(self, x):
        return x.to(torch.float32)


def test_a_current_kernel_is_left_alone():
    assert _adapt_logits_dtype_support(_NewKernel()) is not None
    adapted = _adapt_logits_dtype_support(_NewKernel())
    assert "logits_dtype" in str(inspect.signature(adapted))


def test_missing_kernel_stays_missing():
    assert _adapt_logits_dtype_support(None) is None


@pytest.mark.parametrize(
    ("dtype", "expected"), [(torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16)]
)
def test_an_old_kernel_casts_instead(dtype, expected):
    out = _adapt_logits_dtype_support(_OldKernel())(
        torch.zeros(4, dtype=torch.bfloat16), logits_dtype=dtype
    )
    assert out.dtype == expected


def test_an_old_kernel_still_runs_without_the_keyword():
    out = _adapt_logits_dtype_support(_OldKernel())(torch.zeros(4))
    assert out.dtype == torch.float32


def test_the_installed_kernels_answer_the_keyword():
    dg._lazy_init()
    for impl in (dg._fp8_fp4_mqa_logits_impl, dg._fp8_fp4_paged_mqa_logits_impl):
        if impl is None:
            pytest.skip("DeepGEMM is not installed here")
        signature = str(inspect.signature(impl))
        assert "logits_dtype" in signature or "kwargs" in signature, signature


def test_the_kernel_underneath_really_rejects_it():
    """Control: if the vendored shim accepted the keyword, the adapter above
    would be dead code and the test would prove nothing."""
    vendored = pytest.importorskip(
        "vllm.third_party.deep_gemm._C", reason="vendored DeepGEMM missing"
    )
    one = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(TypeError, match="logits_dtype"):
        vendored.fp8_fp4_paged_mqa_logits(
            (torch.zeros(1), None),
            torch.zeros(1, dtype=torch.uint8),
            torch.zeros(1),
            one,
            one,
            one,
            1,
            logits_dtype=torch.bfloat16,
        )
