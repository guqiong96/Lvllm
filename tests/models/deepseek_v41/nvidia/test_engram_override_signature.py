# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The NVIDIA Engram override keeps the base embedding's parameter surface.

The row-source feature grew `row_source` on the base and at the call site in
`_create_embedding`, but not on this override, so every dsv41 boot died with
`TypeError: ParallelEngramEmbedding.__init__() got an unexpected keyword
argument 'row_source'`.  No CUDA and no model here: the contract is the
signature, and it holds for every parameter, not just that one.
"""

import inspect

from vllm.models.deepseek_v41.common.engram import (
    ParallelEngramEmbedding as BaseParallelEngramEmbedding,
)
from vllm.models.deepseek_v41.nvidia.engram import ParallelEngramEmbedding


def _parameters(cls: type) -> dict[str, inspect.Parameter]:
    return dict(inspect.signature(cls.__init__).parameters)


def test_nvidia_override_accepts_every_keyword_the_base_does():
    base = _parameters(BaseParallelEngramEmbedding)
    override = _parameters(ParallelEngramEmbedding)
    dropped = set(base) - set(override) - {"args", "kwargs"}
    assert not dropped, f"override narrows the base: {sorted(dropped)}"


def test_nvidia_override_keeps_the_base_defaults():
    base = _parameters(BaseParallelEngramEmbedding)
    override = _parameters(ParallelEngramEmbedding)
    changed = {
        name: (base[name].default, override[name].default)
        for name in base
        if name in override and base[name].default != override[name].default
    }
    assert not changed, f"defaults drifted from the base: {changed}"
