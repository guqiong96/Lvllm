# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A step cut into bands must join back row for row, on every axis convention.

Super-chunk runs one step as several bands and joins their outputs. Every band
addresses rows through `slice_model_inputs`, which cuts each per-token input on
the axis `_token_axis` names for it (1-D on 0, a leading length-1 batch axis on
1, `positions` on -1). A cut on the wrong axis, or a key the slicer forgets,
does not raise: it feeds the band some other band's rows and the run produces
plausible text from the wrong tokens. So the join is compared byte for byte, and
each check carries the assertion that shows the comparison can fail.
"""

import ast
import gc
import pathlib

import pytest
import torch

import vllm
from vllm.v1.worker.gpu import super_chunk_plan as sc_plan
from vllm.v1.worker.gpu.super_chunk_plan import (
    _token_axis,
    aligned_token_slice,
    concat_slices,
    slice_model_inputs,
    slice_row_ranges,
)

pytestmark = pytest.mark.cpu_test

TOTAL = 40
BANDS = [(0, 16), (16, 24), (24, 40)]


class _Shared:
    """Anything that is not a per-token input: one object for every band."""


def _inputs():
    return {
        "input_ids": torch.arange(TOTAL, dtype=torch.int64),
        "positions": torch.arange(3 * TOTAL, dtype=torch.int64).reshape(3, TOTAL),
        "inputs_embeds": torch.arange(TOTAL * 4, dtype=torch.float32).reshape(TOTAL, 4),
        "shared": _Shared(),
    }



def test_every_band_cut_joins_back_to_the_original_bytes():
    src = _inputs()
    parts = [slice_model_inputs(src, lo, hi, TOTAL) for lo, hi in BANDS]
    for key in ("input_ids", "positions", "inputs_embeds"):
        axis = _token_axis(src[key], key, TOTAL)
        joined = torch.cat([part[key] for part in parts], dim=axis)
        assert torch.equal(joined, src[key]), f"{key} did not survive the cut on axis {axis}"
        assert joined.shape == src[key].shape
    # Sensitivity: one band short has to break the same comparison.
    short = torch.cat([part["input_ids"] for part in parts[1:]], dim=0)
    assert not torch.equal(short, src["input_ids"])


def test_the_batch_leading_axis_is_the_one_that_is_cut():
    src = _inputs()
    src["inputs_embeds"] = (
        torch.arange(TOTAL * 4, dtype=torch.float32).reshape(TOTAL, 4).unsqueeze(0)
    )
    parts = [slice_model_inputs(src, lo, hi, TOTAL) for lo, hi in BANDS]
    for part in parts:
        assert part["inputs_embeds"].shape == (1, part["inputs_embeds"].shape[1], 4)
    joined = torch.cat(
        [part["inputs_embeds"] for part in parts],
        dim=_token_axis(src["inputs_embeds"], "inputs_embeds", TOTAL),
    )
    assert torch.equal(joined, src["inputs_embeds"])
    assert joined.shape == (1, TOTAL, 4)  # cut on axis 1, not 0


def test_a_shared_entry_is_passed_through_not_copied():
    src = _inputs()
    part = slice_model_inputs(src, 0, 8, TOTAL)
    assert part["shared"] is src["shared"]


def test_a_band_running_past_the_real_rows_is_cut_to_them():
    src = _inputs()
    part = slice_model_inputs(src, TOTAL - 10, 10 * TOTAL, TOTAL)
    assert part["input_ids"].shape == (10,)
    assert torch.equal(part["input_ids"], src["input_ids"][TOTAL - 10 :])


def test_a_tensor_without_the_step_rows_is_refused():
    src = _inputs()
    src["input_ids"] = torch.arange(TOTAL + 1, dtype=torch.int64)
    with pytest.raises(AssertionError, match="token axis"):
        slice_model_inputs(src, 0, 8, TOTAL)


def test_the_plan_wins_when_the_slice_agrees_with_it():
    # A misaligned walk whose widths still add up is refused, not laid out;
    # that refusal is `test_a_slice_the_plan_disagrees_with_names_itself`.
    assert slice_row_ranges([16, 8, 16], TOTAL, BANDS) == BANDS
    assert slice_row_ranges([16, 8, 16], TOTAL) == BANDS


def test_a_slice_the_plan_disagrees_with_names_itself():
    with pytest.raises(ValueError, match="slice 1 carries 9 rows"):
        slice_row_ranges([16, 9, 15], TOTAL, BANDS)
    # The same widths, checked against no plan, pass: the plan is the authority.
    with pytest.raises(ValueError, match="cover 40 rows but the batch has 41"):
        slice_row_ranges([16, 8, 16], TOTAL + 1)


def test_a_per_layer_tuple_is_joined_layer_by_layer():
    widths = [16, 16, 8]
    parts = [
        (torch.full((w, 2), i, dtype=torch.float32), torch.full((w, 1), i, dtype=torch.float32))
        for i, w in enumerate(widths)
    ]
    joined = concat_slices(parts)
    assert isinstance(joined, tuple) and len(joined) == 2
    assert joined[0].shape == (40, 2)
    assert torch.equal(joined[0][:16], torch.zeros(16, 2))
    assert torch.equal(joined[0][16:32], torch.ones(16, 2))
    assert not torch.equal(joined[0], torch.zeros(40, 2))


def test_an_unjoinable_output_is_an_error_not_a_quiet_none():
    with pytest.raises(TypeError, match="cannot join"):
        concat_slices([{"rows": 1}, {"rows": 2}])


def test_a_slice_off_a_kernel_boundary_is_copied_but_keeps_its_rows():
    """A band can start on any row: the plan cuts on a request's own grid, so a
    mixed batch (one decode row plus a prefill) puts a band on row 6, where an
    int64 row sits 48 bytes into the allocation and Triton refuses it."""
    buffer = torch.arange(TOTAL, dtype=torch.int64)
    for lo in (1, 6, 7):
        part = aligned_token_slice(buffer, 0, lo, 8)
        assert part.data_ptr() % 64 == 0, f"a slice at row {lo} reaches a kernel unaligned"
        assert torch.equal(part, buffer[lo : lo + 8])
    even = aligned_token_slice(buffer, 0, 8, 8)
    assert torch.equal(even, buffer[8:16])


def test_a_slice_on_the_boundary_is_still_a_view():
    buffer = torch.arange(TOTAL, dtype=torch.int64)
    part = aligned_token_slice(buffer, 0, 8, 8)
    assert part.untyped_storage().data_ptr() == buffer.untyped_storage().data_ptr(), (
        "an aligned cut must not pay for a copy"
    )
    assert torch.equal(part, buffer[8:16])


def test_the_staged_rope_axis_is_cut_and_aligned_too():
    staged = torch.arange(3 * TOTAL, dtype=torch.int64).reshape(3, TOTAL)
    part = slice_model_inputs({"positions": staged}, 6, 6 + 8, TOTAL)["positions"]
    assert part.data_ptr() % 64 == 0
    assert torch.equal(part, staged[:, 6:14])


#: Every place that walks the plan's bands itself. A band starts where the batch
#: packing puts it, so a raw cut here is a pointer a compiled kernel may refuse.
_BAND_WALK_FILES = (
    "forward_context.py",
    "models/deepseek_v4/attention.py",
    "models/deepseek_v4/compressor.py",
    "models/deepseek_v41/attention.py",
    "models/qwen4_exp/nvidia/qsa.py",
    "models/qwen4_exp/nvidia/ple_layer.py",
    "model_executor/layers/mla.py",
    "models/deepseek_v41/nvidia/model.py",
    "models/glm5next/common/kda.py",
    "model_executor/layers/fused_moe/runner/moe_runner.py",
    "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
)

#: The rows a kernel writes through, so the band has to share that storage:
#: attention output, the fused insert's q, QSA's output, the conv's residual.
_IN_PLACE_DESTINATIONS = frozenset({"out", "q", "attn_output", "residual"})


#: What a loop has to contain to be a band walk at all.
_WALK_SIGNALS = ("slice_forward_context", "slice_token_count", "super_chunk_slice_width")


def _band_walks(tree):
    """For-loops that iterate the plan's bands.

    A component can only run one band's kernels under the right metadata, so
    every walk installs a per-slice forward context: that call, or the slice
    width it reads, is what marks the loop out.
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.For):
            continue
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        if names & set(_WALK_SIGNALS):
            yield node


def _slice_object_names(loop):
    """Names this loop binds to ``slice(a, b)``."""
    names = set()
    for node in ast.walk(loop):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "slice"
        ):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names


def _raw_band_cuts(loop):
    """Per-token tensors a band hands along as a plain view.

    A cut that starts on a variable row is a band cut: that row is the running
    offset, so where it lands in the allocation is whatever the batch packing
    made of it. Left alone: a prefix cut from row 0, which stays on the base
    pointer, and ``metadata[index]``, which selects this band's metadata out of
    a list instead of cutting rows.
    """
    slice_vars = _slice_object_names(loop)
    cuts = []
    for node in ast.walk(loop):
        if not isinstance(node, ast.Subscript) or not isinstance(node.ctx, ast.Load):
            continue
        name = (
            node.value.id
            if isinstance(node.value, ast.Name)
            else getattr(node.value, "attr", None)
        )
        if name is None or name in _IN_PLACE_DESTINATIONS:
            continue
        parts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        for part in parts:
            if isinstance(part, ast.Slice):
                if isinstance(part.lower, ast.Name):
                    cuts.append(f"{name}@{node.lineno}")
            elif isinstance(part, ast.Call) and getattr(part.func, "id", "") == "slice":
                cuts.append(f"{name}@{node.lineno}")
            elif isinstance(part, ast.Name) and part.id in slice_vars:
                cuts.append(f"{name}@{node.lineno}")
    return cuts


def test_no_band_walk_hands_a_raw_view_to_a_kernel():
    root = pathlib.Path(vllm.__file__).parent
    offenders = []
    for rel in _BAND_WALK_FILES:
        tree = ast.parse((root / rel).read_text())
        for loop in _band_walks(tree):
            offenders += [f"{rel}:{cut}" for cut in _raw_band_cuts(loop)]
    assert not offenders, (
        "band slices must go through aligned_token_slice, except the tensors "
        "a kernel writes through: " + ", ".join(sorted(offenders))
    )


def test_the_band_walk_files_are_the_ones_that_slice_bands():
    """Guards the scan itself: a new site that walks bands with a raw cut has
    to show up here, not only in the assertion above."""
    root = pathlib.Path(vllm.__file__).parent
    scanned = set(_BAND_WALK_FILES)
    found = set()
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        # A walk can only run one band under the right metadata, so it has to
        # call one of these; that is what makes the scan complete.
        if not any(signal in text for signal in _WALK_SIGNALS):
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for loop in _band_walks(tree):
            found.add(str(path.relative_to(root)))
    assert found <= scanned, f"band walks outside the scan: {sorted(found - scanned)}"


def test_an_unaligned_cut_outlives_the_call_that_made_it():
    """A band's kernels are launched and left to run, and these models read the
    copy from an aux stream, so the block belongs to the step: released at the
    end of the call it would be handed to the next allocation while still in
    use, which is a fault rather than a wrong number."""
    sc_plan.begin_band_step()
    buffer = torch.arange(TOTAL, dtype=torch.int64)
    part = aligned_token_slice(buffer, 0, 6, 8)
    address = part.data_ptr()
    del part
    gc.collect()
    held = [t for t in sc_plan._BAND_SLICE_KEEPALIVE if t.data_ptr() == address]
    assert held, "the copy was released while this step still had kernels to run"
    assert torch.equal(held[0], buffer[6:14])


def test_an_aligned_cut_costs_nothing_held():
    sc_plan.begin_band_step()
    buffer = torch.arange(TOTAL, dtype=torch.int64)
    aligned_token_slice(buffer, 0, 8, 8)
    assert not sc_plan._BAND_SLICE_KEEPALIVE, "an aligned cut is a view; nothing to hold"


def test_the_step_forgets_the_copies_it_held():
    sc_plan.begin_band_step()
    buffer = torch.arange(TOTAL, dtype=torch.int64)
    aligned_token_slice(buffer, 0, 6, 8)
    assert sc_plan._BAND_SLICE_KEEPALIVE
    sc_plan.begin_band_step()
    assert not sc_plan._BAND_SLICE_KEEPALIVE, "copies would pile up across steps"
