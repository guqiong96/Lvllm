# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MTP hand-off runs at band size and holds one copy of a step's rows.

The drafter reads the target's pre-hc_head rows by absolute row after the step,
so the storage has to span the step. What may not span the step is the write: a
super-chunk step hands this stage one band at a time, the same rule every other
per-token stage follows. These tests compare a banded walk against a plain step
rather than against another walk, because band-vs-band passes when both bands
are wrong, and they measure the width of every write, because two walks that
agree byte for byte can still differ in how much they touch at once.
"""

import ast
import inspect
from pathlib import Path

import pytest
import torch

from vllm.models.deepseek_v4.common import spec_decode
from vllm.v1.worker.gpu import super_chunk_plan

TOTAL = 4096
INNER = 1024
HC = 4
HIDDEN = 8
HC_DIM = HC * HIDDEN

MODEL_FILES = (
    "vllm/models/deepseek_v4/nvidia/model.py",
    "vllm/models/deepseek_v4/amd/model.py",
    "vllm/models/deepseek_v4/xpu/model.py",
    "vllm/models/deepseek_v4/cpu/model.py",
    "vllm/models/deepseek_v41/nvidia/model.py",
    "vllm/models/deepseek_v41/amd/model.py",
    "vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/decode.py",
)


def rows(total: int = TOTAL, seed: int = 0) -> torch.Tensor:
    base = torch.arange(total * HC_DIM, dtype=torch.float32) + seed * 977
    return base.view(total, HC, HIDDEN)


class Recorder:
    """A buffer that records the row range of every write it takes."""

    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor
        self.shape = tensor.shape
        self.writes: list[tuple[int, int]] = []

    def __getitem__(self, key):
        part = self._tensor[key]
        self.writes.append((key.start, key.stop))
        return part


def bands(total: int, width: int = INNER) -> list[tuple[int, int]]:
    return [(lo, min(lo + width, total)) for lo in range(0, total, width)]


@pytest.fixture
def banded(monkeypatch):
    """Make the helper see a super-chunk step, whatever the caller's rows are."""

    def apply(width: int = INNER):
        monkeypatch.setattr(
            spec_decode, "is_forward_context_available", lambda: True, raising=False
        )
        monkeypatch.setattr(
            "vllm.forward_context.is_forward_context_available", lambda: True
        )
        monkeypatch.setattr(
            "vllm.forward_context.get_forward_context", lambda: object()
        )
        monkeypatch.setattr(
            super_chunk_plan,
            "token_axis_bands",
            lambda ctx, total_rows: bands(total_rows, width),
        )

    return apply


def test_a_banded_step_hands_over_what_a_plain_step_hands_over(banded):
    source = rows()
    plain = torch.zeros(TOTAL, HC_DIM)
    spec_decode.stash_mtp_target_hidden_states(plain, source)
    assert torch.count_nonzero(plain) > 0, "the plain step wrote nothing: no baseline"

    walked = torch.zeros(TOTAL, HC_DIM)
    banded()
    spec_decode.stash_mtp_target_hidden_states(walked, source)
    assert torch.equal(walked, plain), "the banded walk is not the step it walks"


def test_the_handoff_never_writes_wider_than_a_band(banded):
    banded()
    buffer = Recorder(torch.zeros(TOTAL, HC_DIM))
    spec_decode.stash_mtp_target_hidden_states(buffer, rows())

    assert buffer.writes, "the hand-off wrote nothing"
    widest = max(stop - start for start, stop in buffer.writes)
    assert widest <= INNER, f"one write covered {widest} rows, the band is {INNER}"
    covered = sorted(buffer.writes)
    assert covered[0][0] == 0 and covered[-1][1] == TOTAL, f"rows missed: {covered}"
    for previous, following in zip(covered, covered[1:]):
        assert previous[1] == following[0], f"gap or overlap: {covered}"


def test_a_step_wider_than_its_buffer_is_refused_not_widened(banded):
    """An inner-sized buffer on a wide step means the stage was never banded."""
    banded()
    buffer = torch.zeros(INNER, HC_DIM)
    with pytest.raises(NotImplementedError, match="band"):
        spec_decode.stash_mtp_target_hidden_states(buffer, rows(TOTAL))


def test_the_handoff_replaces_what_the_last_step_left():
    buffer = torch.full((TOTAL, HC_DIM), torch.nan)
    spec_decode.stash_mtp_target_hidden_states(buffer, rows(TOTAL, seed=1))
    stale = buffer.clone()
    spec_decode.stash_mtp_target_hidden_states(buffer, rows(TOTAL, seed=2))
    assert not torch.equal(buffer, stale), "the step's rows did not replace the last"
    assert not torch.isnan(buffer).any(), "rows the step covers were never written"


def test_only_the_shared_writer_touches_the_buffer():
    root = Path(inspect.getfile(spec_decode)).parents[4]
    for name in MODEL_FILES:
        tree = ast.parse((root / name).read_text())
        offenders = sorted(
            {
                node.lineno
                for node in ast.walk(tree)
                if isinstance(node, ast.Assign)
                for target in node.targets
                if isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Attribute)
                and target.value.attr == "_mtp_hidden_buffer"
            }
        )
        assert not offenders, f"{name} writes the buffer at {offenders}"

    source = inspect.getsource(spec_decode.stash_mtp_target_hidden_states)
    assert source.count("token_axis_bands(") == 1, "the band walk has more than one home"
