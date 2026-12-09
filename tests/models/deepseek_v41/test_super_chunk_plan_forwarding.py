# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The step's plan must reach the metadata build (no CUDA needed).

The runner cuts a super-chunk step into ``inner``-wide slices and hands the plan
to ``model_state.prepare_attn``, which builds one metadata per slice; the model
side walks that list. This state accepted the argument only to keep a boot from
raising ``TypeError`` (2026-11-13) and never passed it on, so a wide step was
built as ONE stage: measured 2026-12-09 on DeepSeek-V4.1-Flash / 2x3090, the
first 5019-row prefill ran unbanded and died in an illegal access inside
``_forward_prefill``, while the same step on the DeepSeek-V4.0 states walks 5
slices.

So the contract is on the argument's route, not on any buffer: the plan the
runner passes is the plan the metadata build gets.
"""

import ast
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.super_chunk_plan import SuperChunkPlan
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
from vllm.models.deepseek_v41.nvidia.specialized_decode.runtime.model_state import (
    DeepseekV41MetadataGraphModelState,
    DeepseekV41SpecializedDecodeModelState,
)

PLAN = SuperChunkPlan(inner=1024, num_tokens=5019, bounds=((0, 1024), (4095, 5019)))


class _Group:
    prefix_replay_tokens = 0
    prefix_cacheable = False


def _state(cls):
    """An instance carrying only what ``prepare_attn`` reads."""
    state = cls.__new__(cls)
    state._replay = None
    state.decoder_replay_layers = None
    state.pcp_size = 1
    state._recording = None
    state.device = torch.device("cpu")
    state.graphs = SimpleNamespace(can_record=lambda groups: False)
    return state


def _record_build(monkeypatch, cls=DefaultModelState):
    """Capture what reaches ``DefaultModelState.prepare_attn``."""
    seen: dict = {}

    def fake(self, *args, **kwargs):
        seen.update(kwargs)
        return {}

    monkeypatch.setattr(cls, "prepare_attn", fake)
    return seen


def _run(state, monkeypatch):
    seen = _record_build(monkeypatch)
    state.prepare_attn(
        SimpleNamespace(),
        SimpleNamespace(),
        (),
        None,
        [[_Group()]],
        SimpleNamespace(kv_cache_groups=[_Group()]),
        super_chunk_plan=PLAN,
    )
    return seen


@pytest.mark.parametrize(
    "cls",
    [
        DeepseekV41ModelState,
        DeepseekV41MetadataGraphModelState,
        DeepseekV41SpecializedDecodeModelState,
    ],
)
def test_the_step_plan_reaches_the_metadata_build(cls, monkeypatch):
    seen = _run(_state(cls), monkeypatch)
    assert seen.get("super_chunk_plan") is PLAN, (
        f"{cls.__name__} built its metadata for plan "
        f"{seen.get('super_chunk_plan')!r}, not for the step's slices"
    )


def test_a_state_that_drops_the_argument_is_caught(monkeypatch):
    """The control: the body as it was before must show the build a plain step."""

    class _Unbanded(DeepseekV41ModelState):
        def prepare_attn(
            self, input_batch, *args, model_specific_attn_metadata=None, **kwargs
        ):
            return self._build_attn_metadata(
                input_batch,
                *args,
                model_specific_attn_metadata=model_specific_attn_metadata,
            )

    seen = _record_build(monkeypatch)
    _Unbanded.prepare_attn(
        _state(_Unbanded),
        SimpleNamespace(),
        SimpleNamespace(),
        (),
        None,
        [[_Group()]],
        SimpleNamespace(kv_cache_groups=[_Group()]),
        super_chunk_plan=PLAN,
    )
    assert "super_chunk_plan" not in seen


def test_the_default_state_forwards_it_as_the_build_plan(monkeypatch):
    """The other half of the route: ``plan=`` is what makes the slices."""
    seen: dict = {}

    def fake_build(**kwargs):
        seen.update(kwargs)
        return {}

    monkeypatch.setattr(
        "vllm.v1.worker.gpu.model_states.default.build_attn_metadata", fake_build
    )
    state = DefaultModelState.__new__(DefaultModelState)
    state.mm_prefix_ranges = None
    upper = np.array([4096, 0], dtype=np.int32)
    DefaultModelState.prepare_attn(
        state,
        SimpleNamespace(
            query_start_loc_np=np.array([0, 4096], dtype=np.int32),
            query_start_loc=np.array([0, 4096], dtype=np.int32),
            num_reqs=1,
            num_tokens=4096,
            max_query_len=4096,
            seq_lens=None,
            seq_lens_cpu_upper_bound=upper,
            is_prefilling_np=np.array([True]),
            positions=None,
            prompt_lens=None,
            idx_mapping_np=np.array([0]),
            fast_prefill=None,
            pcp=None,
            dcp_local_seq_lens=None,
            dcp_local_seq_lens_cpu_upper_bound=None,
        ),
        SimpleNamespace(),
        (),
        None,
        [],
        SimpleNamespace(kv_cache_groups=[]),
        super_chunk_plan=PLAN,
    )
    assert seen.get("plan") is PLAN


def test_every_slice_call_names_its_grid_layers():
    """A slice call without its layers quietly returns the whole step.

    ``slice_forward_context`` answers with the context unchanged when none of the
    named entries is a slice list, so the call that forgets the list runs the
    component unbanded. The one that did (the Engram hash loop) was on a branch
    no step had reached until this file's other tests' route existed.
    """
    root = pathlib.Path(__file__).resolve().parents[3] / "vllm"
    offenders = []
    for path in root.rglob("*.py"):
        text = path.read_text()
        if "slice_forward_context" not in text:
            continue
        try:
            tree = ast.parse(text, filename=str(path))
        except SyntaxError:  # pragma: no cover - not a source file we ship
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", None) == "slice_forward_context"
                and len(node.args) < 3
                and not any(k.arg == "layers" for k in node.keywords)
            ):
                offenders.append(f"{path.relative_to(root.parent)}:{node.lineno}")
    assert not offenders, f"slice_forward_context called without its grid: {offenders}"


WALK_MARKS = (
    "slice_forward_context(",
    "aligned_token_slice(",
    "super_chunk_rows(",
    "narrow_common_attn_metadata(",
    "slice_request_rows(",
)


def _names_of(tree: ast.AST) -> tuple[set[str], set[str], bool]:
    """Names the module binds, names it reads, and whether it star-imports."""
    import builtins

    bound = set(dir(builtins)) | {
        "__annotations__",
        "__builtins__",
        "__class__",
        "__doc__",
        "__file__",
        "__name__",
        "__path__",
    }
    loaded: set[str] = set()
    star = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    star = True
                bound.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                bound.add(node.id)
            else:
                loaded.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.Global):
            bound.update(node.names)
    return bound, loaded, star


def test_a_walk_file_binds_every_name_it_reads():
    """A helper the walk forgot to import is a crash, not a warning.

    The Engram walk read ``aligned_token_slice`` on three lines the module never
    imported; the branch could not run until the step's plan reached it, and then
    the first banded step died on the name.
    """
    root = pathlib.Path(__file__).resolve().parents[3] / "vllm"
    offenders = []
    checked = 0
    for path in root.rglob("*.py"):
        text = path.read_text()
        if "__pycache__" in path.parts or not any(m in text for m in WALK_MARKS):
            continue
        checked += 1
        bound, loaded, star = _names_of(ast.parse(text, filename=str(path)))
        missing = sorted(loaded - bound)
        if star or missing:
            offenders.append(
                f"{path.relative_to(root.parent)}"
                + (" star-import" * star)
                + (f" reads unbound {missing}" * bool(missing))
            )
    assert checked > 20, f"the walk files were not found, only {checked} checked"
    assert not offenders, f"walk files with names they never bind: {offenders}"
