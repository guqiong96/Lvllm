# SPDX-License-Identifier: Apache-2.0
"""The pool-decode launch vs the kernels it launches (no CUDA, no boot).

lk_moe's pool gemms take their addressing as constexprs, and the ones left out
do not fail: they compile with the kernel's own default, which is a second
derivation of that number -- for SCALE_GROUP_N a different scale stride, so the
gemm reads a scale that belongs to another column and nothing anywhere reports
it. This reads the launch sites and the installed signatures and asks the one
question that matters: is every parameter a kernel declares actually named
here, and is every name here a parameter the kernel has.

The reader is pointed at a broken copy of the launch first: a run that finds
nothing because it cannot read would otherwise look like a pass.
"""

import ast
import inspect
import pathlib
import re

import vllm.model_executor.layers.fused_moe.routed_experts as routed_experts
from lk_moe._hybrid_gemv_16b import moe_down_16, moe_gateup_16
from lk_moe._hybrid_gemv_kernel import (
    moe_down,
    moe_gateup,
    reduce_down,
    reduce_gate,
    slot_table_fill,
)

SOURCE = pathlib.Path(routed_experts.__file__)

KERNELS = {
    k.__name__: k
    for k in (moe_gateup, moe_down, reduce_gate, reduce_down, slot_table_fill,
              moe_gateup_16, moe_down_16)
}

# A kernel parameter the launch does not name compiles to the kernel's default.
# These are the ones whose default is a claim about bytes, not a tuning knob.
MUST_BE_STATED = {"moe_gateup": ("SCALE_GROUP_N", "LAYOUT", "RB_UP"),
                  "moe_down": ("SCALE_GROUP_N", "LAYOUT")}


def _params(kernel):
    sig = inspect.signature(kernel.fn)
    required = [n for n, p in sig.parameters.items()
                if p.default is inspect.Parameter.empty]
    return required, [n for n in sig.parameters if n not in required]


def _sites(source_text):
    """(line, kernel, keywords, positional count) for each `kernel[grid](...)`."""
    tree = ast.parse(source_text)
    launch = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "_pool_decode_launch")
    found = []
    for node in ast.walk(launch):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in KERNELS):
            continue
        found.append((node.lineno, node.func.value.id,
                      {k.arg for k in node.keywords if k.arg}, len(node.args)))
    return found


def _problems(source_text):
    out = []
    for line, name, kwargs, npos in _sites(source_text):
        required, optional = _params(KERNELS[name])
        passed = kwargs | set(list(inspect.signature(KERNELS[name].fn).parameters)[:npos])
        out += [f"{line}:{name}: passes {k}, which the kernel does not take"
                for k in sorted(kwargs - set(required) - set(optional))]
        out += [f"{line}:{name}: does not pass required {r}"
                for r in required if r not in passed]
    return out


def test_the_reader_finds_the_launch_sites_and_the_broken_copy():
    sites = _sites(SOURCE.read_text())
    assert len(sites) >= 7, f"the reader found {sites}, not the pool-decode launch"
    broken = re.sub(r"\bSCALE_GROUP_N\b", "NOT_A_PARAM", SOURCE.read_text(),
                    count=1)
    if broken == SOURCE.read_text():
        raise AssertionError("the planted copy was not planted: the launch moved")
    problems = _problems(broken)
    assert any("NOT_A_PARAM" in p for p in problems), problems


def test_no_launch_site_passes_a_name_the_kernel_lacks():
    assert _problems(SOURCE.read_text()) == []


def test_the_scale_addressing_is_stated_at_both_arithmetic_launches():
    text = SOURCE.read_text()
    for name, names in MUST_BE_STATED.items():
        stated = [n for _, k, kw, _ in _sites(text) if k == name for n in names
                  if n in kw]
        assert len(stated) == len(names), f"{name} leaves {names} to its defaults"


def test_16_bit_experts_are_launched_on_the_16_bit_kernels():
    # moe_gateup has no 16-bit branch: launched for bf16 rows it would sum
    # nothing and write zeros, and the step would still look like it ran.
    text = SOURCE.read_text()
    launched = {k for _, k, _, _ in _sites(text)}
    assert {"moe_gateup_16", "moe_down_16"} <= launched
