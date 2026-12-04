# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Every forward asks should_use_gpu_prefill, so every answer must be sayable.

The method gates the GPU-prefill tier four ways -- the graph mode, an in-flight
capture, the layer's membership, and the row count -- and each way has a real
incident or a real recipe behind it: the tier inside a capture drove the peer
rank into a 13-minute deadlock (2026-11-11, tests/v1/worker), the row gate is
what keeps narrow forwards on the decode path, and the mode is a field the
ForwardContext dataclass always declares, so the method must read it directly.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.layers.fused_moe import routed_experts as RE

SOURCE = Path(RE.__file__)

MIN_BATCH = 1024


def decide(
    monkeypatch,
    rows: int,
    *,
    member: bool = True,
    mode: CUDAGraphMode = CUDAGraphMode.NONE,
    capturing: bool = False,
) -> bool:
    layer = SimpleNamespace(is_gpu_prefill_layer=member)
    monkeypatch.setattr(
        RE, "get_gpu_prefill_min_batch_size", lambda: MIN_BATCH, raising=False
    )
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: capturing
    )
    context = ForwardContext(
        no_compile_layers={}, attn_metadata={}, slot_mapping={},
        cudagraph_runtime_mode=mode,
    )
    with override_forward_context(context):
        return RE.RoutedExperts.should_use_gpu_prefill(
            layer, torch.zeros(rows, 8)
        )


def test_the_row_gate_is_the_batch_size_and_not_one_more(monkeypatch):
    assert decide(monkeypatch, MIN_BATCH - 1) is False
    assert decide(monkeypatch, MIN_BATCH) is True
    assert decide(monkeypatch, MIN_BATCH + 4096) is True


@pytest.mark.parametrize(
    "mode,want",
    [
        (CUDAGraphMode.NONE, True),
        (CUDAGraphMode.FULL, False),
        (CUDAGraphMode.PIECEWISE, False),
    ],
)
def test_a_cudagraph_replay_defers_the_tier_whatever_the_mode_says(
    monkeypatch, mode, want
):
    # A replayed graph carries the rows the capture fixed, not this forward's;
    # only these three modes can sit in the field, so this is the whole domain.
    assert decide(monkeypatch, MIN_BATCH * 4, mode=mode) is want


def test_the_field_refuses_a_composite_mode_so_the_table_above_is_the_domain():
    # The recipe names (FULL_DECODE_ONLY, FULL_AND_PIECEWISE) are config-time;
    # the runtime mode is always resolved to one of the three above.
    for composite in (CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL_AND_PIECEWISE):
        with pytest.raises(AssertionError, match="Invalid cudagraph runtime mode"):
            ForwardContext(
                no_compile_layers={}, attn_metadata={}, slot_mapping={},
                cudagraph_runtime_mode=composite,
            )
    # Control: the refusal is about composites, not about the field.
    for runtime in (
        CUDAGraphMode.NONE,
        CUDAGraphMode.PIECEWISE,
        CUDAGraphMode.FULL,
    ):
        ForwardContext(
            no_compile_layers={}, attn_metadata={}, slot_mapping={},
            cudagraph_runtime_mode=runtime,
        )


def test_a_stream_capture_defers_the_tier(monkeypatch):
    # The 2026-11-11 deadlock: the CPU fallback inside a capture.
    assert decide(monkeypatch, MIN_BATCH * 4, capturing=True) is False
    # Control: the same rows with no capture open take the tier.
    assert decide(monkeypatch, MIN_BATCH * 4, capturing=False) is True


@pytest.mark.parametrize("rows", [MIN_BATCH, MIN_BATCH * 4])
@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL])
def test_a_layer_outside_the_tier_never_asks_it(monkeypatch, rows, mode):
    assert decide(monkeypatch, rows, member=False, mode=mode) is False


def test_all_three_guards_agree_on_deferring(monkeypatch):
    assert decide(
        monkeypatch, MIN_BATCH * 4, member=True,
        mode=CUDAGraphMode.FULL, capturing=True,
    ) is False


def test_no_forward_context_refuses_to_answer(monkeypatch):
    # The tier decides per forward, so a forward with no context is a bug to
    # raise on, not a forward to guess a width for.
    monkeypatch.setattr(
        RE, "get_gpu_prefill_min_batch_size", lambda: MIN_BATCH, raising=False
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    layer = SimpleNamespace(is_gpu_prefill_layer=True)
    with override_forward_context(None), pytest.raises(AssertionError):
        RE.RoutedExperts.should_use_gpu_prefill(layer, torch.zeros(MIN_BATCH, 8))


def _method_scan(source: str) -> tuple[list[int], int]:
    """(lines consulting the context by reflection, lines reading the mode)."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "should_use_gpu_prefill":
            reflected = [
                n.lineno
                for n in ast.walk(node)
                if isinstance(n, ast.Call)
                and getattr(n.func, "id", "") in ("hasattr", "getattr")
            ]
            direct = sum(
                1
                for n in ast.walk(node)
                if isinstance(n, ast.Attribute) and n.attr == "cudagraph_runtime_mode"
            )
            return reflected, direct
    raise AssertionError("should_use_gpu_prefill is not in the module any more")


def test_the_mode_is_read_not_asked_about():
    reflected, direct = _method_scan(SOURCE.read_text())
    assert direct >= 1, "the method never reads cudagraph_runtime_mode"
    assert not reflected, (
        "the graph mode is a declared field; hasattr/getattr around it is a "
        f"second answer at lines {reflected}")


def test_the_scan_notices_reflection_when_it_returns():
    # Control for the case above: the scanner is not vacuously satisfied.
    reflected, direct = _method_scan(
        "def should_use_gpu_prefill(self, hidden_states):\n"
        "    ctx = get_forward_context()\n"
        "    if hasattr(ctx, 'cudagraph_runtime_mode'):\n"
        "        return ctx.cudagraph_runtime_mode is None\n"
    )
    assert reflected and direct == 1, (
        f"the scanner answers ({reflected}, {direct}) on decoy code that is "
        "exactly what the case above forbids")
