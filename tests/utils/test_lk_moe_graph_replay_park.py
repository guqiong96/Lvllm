# SPDX-License-Identifier: Apache-2.0
"""The pool pump is parked around every CUDA-graph replay (no GPU needed).

The pump issues CUDA calls from its own thread; running them while
cuGraphLaunch is in flight stalls the pump lane inside libcuda (and deadlocks
on P2P-patched drivers). Replays therefore have to go through the same
pause -> wait fences -> replay -> resume window as captures, for the
speculator's graphs too, not only the target's.
"""

import ast
import contextlib
import pathlib
import sys
from types import SimpleNamespace

import pytest

import vllm.compilation.breakable_cudagraph as breakable_mod
import vllm.compilation.cuda_graph as cuda_graph_mod
import vllm.utils.lk_moe_env as lk_moe_env
import vllm.v1.worker.gpu.cudagraph_utils as cudagraph_utils
from vllm.config.compilation import CUDAGraphMode

REPO = pathlib.Path(__file__).resolve().parents[2]
PARKED_REPLAY_SITES = (
    "vllm/v1/worker/gpu/cudagraph_utils.py",
    "vllm/compilation/breakable_cudagraph.py",
    "vllm/compilation/cuda_graph.py",
    "vllm/v1/worker/encoder_cudagraph.py",
)


@pytest.fixture
def pump(monkeypatch):
    state = {"paused": False, "log": []}

    def pause(drain=True):
        assert drain is True
        state["paused"] = True
        state["log"].append("pause")

    def resume():
        state["paused"] = False
        state["log"].append("resume")

    def fences(stream):
        assert state["paused"], "fences ran outside the park window"
        state["log"].append(("fences", stream))

    fake_lk_moe = SimpleNamespace(
        pool_capture_pause=pause,
        pool_capture_resume=resume,
        pool_wait_all_fences=fences,
    )
    monkeypatch.setitem(sys.modules, "lk_moe", fake_lk_moe)
    monkeypatch.setattr(lk_moe_env, "is_lk_pool_enabled", lambda: True)
    monkeypatch.setattr(
        cudagraph_utils.torch.cuda,
        "current_stream",
        lambda: SimpleNamespace(cuda_stream=1234),
    )
    return state


def _fake_offloader(log):
    class FakeOffloader:
        @staticmethod
        def sync_prev_onload():
            log.append("sync_prev")

    return FakeOffloader()


class _Desc:
    cg_mode = CUDAGraphMode.FULL


def test_run_fullgraph_parks_the_pump_around_replay(pump, monkeypatch):
    log = pump["log"]
    monkeypatch.setattr(cudagraph_utils, "get_offloader", lambda: _fake_offloader(log))

    class Graph:
        def replay(self):
            assert pump["paused"], "replay ran outside the park window"
            log.append("replay")

    desc = _Desc()
    manager = object.__new__(cudagraph_utils.CudaGraphManager)
    manager.graphs = {desc: Graph()}
    manager.run_fullgraph(desc)
    assert log == ["sync_prev", "pause", ("fences", 1234), "replay", "resume"]


def test_run_fullgraph_without_the_park_is_refused(pump, monkeypatch):
    """Must-fail control: the graph's paused assertion catches a missing park."""
    log = pump["log"]
    monkeypatch.setattr(cudagraph_utils, "get_offloader", lambda: _fake_offloader(log))
    monkeypatch.setattr(
        lk_moe_env, "lk_pool_pump_parked", lambda: contextlib.nullcontext()
    )

    class Graph:
        def replay(self):
            assert pump["paused"], "replay ran outside the park window"
            log.append("replay")

    desc = _Desc()
    manager = object.__new__(cudagraph_utils.CudaGraphManager)
    manager.graphs = {desc: Graph()}
    with pytest.raises(AssertionError, match="outside the park window"):
        manager.run_fullgraph(desc)


def test_breakable_replay_parks_the_pump_around_replay(pump, monkeypatch):
    log = pump["log"]
    monkeypatch.setattr(breakable_mod, "get_offloader", lambda: _fake_offloader(log))

    class Capture:
        def replay(self):
            assert pump["paused"], "replay ran outside the park window"
            log.append("replay")

    wrapper = object.__new__(breakable_mod.BreakableCUDAGraphWrapper)
    wrapper.is_debugging_mode = False
    entry = SimpleNamespace(capture=Capture(), output="out")
    assert wrapper._replay(entry, (), {}) == "out"
    assert log == ["sync_prev", "pause", ("fences", 1234), "replay", "resume"]


def test_cuda_graph_wrapper_replay_parks_the_pump_around_replay(pump, monkeypatch):
    log = pump["log"]
    monkeypatch.setattr(cuda_graph_mod, "get_offloader", lambda: _fake_offloader(log))
    desc = _Desc()
    monkeypatch.setattr(cuda_graph_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        cuda_graph_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            batch_descriptor=desc, cudagraph_runtime_mode=CUDAGraphMode.FULL
        ),
    )

    class Graph:
        def replay(self):
            assert pump["paused"], "replay ran outside the park window"
            log.append("replay")

    wrapper = object.__new__(cuda_graph_mod.CUDAGraphWrapper)
    wrapper.runtime_mode = CUDAGraphMode.FULL
    wrapper.is_debugging_mode = False
    wrapper.concrete_cudagraph_entries = {
        desc: SimpleNamespace(cudagraph=Graph(), output="out")
    }
    assert wrapper() == "out"
    assert log == ["sync_prev", "pause", ("fences", 1234), "replay", "resume"]


def _parks_replay(source: str, label: str) -> None:
    """Every `.replay()` call in `source` sits inside `with lk_pool_pump_parked()`."""
    tree = ast.parse(source, filename=label)
    replays = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "replay"
    ]
    assert replays, f"{label}: no replay calls found; the scan went stale"
    for node in replays:
        # Walk downward from every with-statement instead of tracking parents.
        covered = False
        for with_node in (n for n in ast.walk(tree) if isinstance(n, ast.With)):
            if not any(
                isinstance(item.context_expr, ast.Call)
                and isinstance(item.context_expr.func, ast.Name)
                and item.context_expr.func.id == "lk_pool_pump_parked"
                for item in with_node.items
            ):
                continue
            for child in ast.walk(with_node):
                if child is node:
                    covered = True
                    break
            if covered:
                break
        assert covered, f"{label}:{node.lineno}: replay is outside lk_pool_pump_parked()"


def test_every_graph_replay_site_runs_inside_the_pump_park():
    for rel in PARKED_REPLAY_SITES:
        _parks_replay((REPO / rel).read_text(), rel)


def test_the_replay_site_scan_rejects_an_unparked_replay():
    """Must-fail control: the AST gate really reads the with-context."""
    with pytest.raises(AssertionError, match="outside lk_pool_pump_parked"):
        _parks_replay("def bad(g):\n    g.replay()\n", "<control>")
