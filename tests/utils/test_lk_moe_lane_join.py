# SPDX-License-Identifier: Apache-2.0
"""Joining the two halves of a decode row without rounding each of them (no CUDA).

A pool-decode row is summed twice: the device half takes the resident experts,
the host half the rest. Adding the two rounded results is order-free but NOT
partition-free -- the answer moves when the pool changes which side owns which
of the row's k experts. Each half therefore keeps its rounding error beside its
accumulated value (a lane) and the two meet in `join_split`, which rounds once.
That needs three things to line up: the lane buffers, the flag that makes each
half write them, and a build that has the argument and the constexpr.

The installed wheel is probed rather than version-matched, and asking for the
join on a build that cannot do it is an error here: falling back to the plain
add would run a configuration whose numbers are not the one that was asked for.
"""

import ast
import inspect
import pathlib

import pytest

import vllm.model_executor.layers.fused_moe.routed_experts as routed_experts

SOURCE = pathlib.Path(routed_experts.__file__)


@pytest.fixture
def both_knobs_on(monkeypatch):
    monkeypatch.setattr(routed_experts, "_LK_POOL_LANE_JOIN", True)
    monkeypatch.setattr(routed_experts, "_LK_POOL_ROW_CONTRACT", True)
    monkeypatch.setattr(routed_experts.RoutedExperts, "_lane_join_ok", None)


def test_the_join_needs_the_row_contract_with_it(monkeypatch):
    # Without the contract neither half keeps a residual, so there is nothing to
    # join and the plain add is the whole story.
    monkeypatch.setattr(routed_experts, "_LK_POOL_LANE_JOIN", True)
    monkeypatch.setattr(routed_experts, "_LK_POOL_ROW_CONTRACT", False)
    assert routed_experts.lk_lane_join() is False
    monkeypatch.setattr(routed_experts, "_LK_POOL_LANE_JOIN", False)
    monkeypatch.setattr(routed_experts, "_LK_POOL_ROW_CONTRACT", True)
    assert routed_experts.lk_lane_join() is False


def test_the_installed_build_has_both_ends_of_the_lane() -> None:
    # The contract with the wheel, checked here rather than at the first decode
    # step: reduce_down's constexpr and cpu_decode's argument arrived together.
    assert routed_experts.lk_lane_build_support() == (True, True)


def test_the_probe_asks_the_binding_it_will_call(both_knobs_on) -> None:
    # A signature read off a different object would answer for a build the
    # decode does not use.
    import lk_moe

    cls = getattr(lk_moe, "MOE_NVFP4", None)
    doc = str(getattr(getattr(cls, "cpu_decode", None), "__doc__", ""))
    assert ("output_lane_gpu" in doc) is routed_experts.lk_lane_build_support()[1]


def test_a_build_that_cannot_join_is_refused(monkeypatch, both_knobs_on) -> None:
    monkeypatch.setattr(routed_experts, "lk_lane_build_support",
                        lambda: (True, False))
    with pytest.raises(RuntimeError, match="LK_POOL_LANE_JOIN"):
        routed_experts.lk_lane_join()
    monkeypatch.setattr(routed_experts.RoutedExperts, "_lane_join_ok", None)
    monkeypatch.setattr(routed_experts, "lk_lane_build_support",
                        lambda: (False, True))
    with pytest.raises(RuntimeError, match="reduce_down LANE=False"):
        routed_experts.lk_lane_join()


def _body(name):
    return next(n for n in ast.walk(ast.parse(SOURCE.read_text()))
                if isinstance(n, ast.FunctionDef) and n.name == name)


def _assignments(fn, target):
    """RoutedExperts.<target> = torch.zeros(...) nodes inside one function."""
    return [ast.unparse(c) for c in ast.walk(fn)
            if isinstance(c, ast.Assign)
            and any(isinstance(t, ast.Attribute) and t.attr == target
                    for t in c.targets)]


def test_the_decode_joins_the_lanes_instead_of_adding_rounded_halves():
    decode = ast.unparse(_body("_cpu_decode"))
    branches = [n for n in ast.walk(_body("_cpu_decode")) if isinstance(n, ast.If)
                and "lk_lane_join" in ast.unparse(n.test)]
    assert branches, "_cpu_decode does not branch on the join"
    # The branch's own body, not its else: the else is the run without the join,
    # and that one adds rounded halves by design.
    joined = max(("".join(ast.unparse(st) for st in n.body) for n in branches),
                 key=len)
    assert "_lk_join_rows" in joined or "join_split" in joined, joined[:200]
    assert ".add_(" not in joined, "the joined branch still rounds both halves"
    # The two lanes it joins are the two buffers, not something invented here.
    assert "output_gpu_lane" in decode and "pool_gout_lane" in decode


def test_the_join_is_launched_with_both_lanes_of_the_right_width():
    """Both lanes are fp64 and live where the fp32 rows they belong to live."""
    body = _body("_initialize_cuda_graph_buffers")
    lane_allocs = _assignments(body, "output_gpu_lane")
    assert lane_allocs, "_initialize_cuda_graph_buffers never allocates it"
    assert "torch.float64" in lane_allocs[0], "output_gpu_lane is not the fp64"
    assert _assignments(body, "output_gpu")
    lane_shape = lane_allocs[0].split("torch.zeros", 1)[1].split(")")[0]
    sibling_shape = _assignments(body, "output_gpu")[0].split(
        "torch.zeros", 1)[1].split(")")[0]
    assert lane_shape == sibling_shape, (lane_shape, sibling_shape)
    # The device lane is a shared buffer now: it follows pool_gout's shape
    # through the grow rule, and only pool_gout's row count.
    pool = _body("_init_pool_decode")
    grows = {c.args[0].value: c
             for c in ast.walk(pool)
             if isinstance(c, ast.Call) and c.args
             and isinstance(c.args[0], ast.Constant)
             and isinstance(c.args[0].value, str)}
    assert {"pool_gout", "pool_gout_lane"} <= set(grows)
    gout, lane = grows["pool_gout"], grows["pool_gout_lane"]
    assert ast.unparse(gout.args[1]) == ast.unparse(lane.args[1])
    lane_dtype = [k for k in lane.keywords if k.arg == "dtype"]
    assert lane_dtype and "float64" in ast.unparse(lane_dtype[0].value)


def test_the_host_half_is_told_where_to_put_its_residual():
    # Without this the host half collapses its residual inside the gemv and the
    # join adds an accumulator to a lane of zeros: numbers, quietly wrong.
    decode = _body("_cpu_decode")
    sites = [c for c in ast.walk(decode)
             if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
             and c.func.attr == "cpu_decode"]
    assert sites, "_cpu_decode does not call cpu_decode"
    keywords = {k.arg for c in sites for k in c.keywords}
    assert "output_lane_gpu" in keywords


def test_the_host_lane_is_sized_for_every_row_the_decode_can_return():
    # join_split reads `rows * hidden` elements from the lane, so the lane has
    # to be as wide as the output it belongs to, not as wide as one token.
    body = ast.unparse(_body("_initialize_cuda_graph_buffers"))
    lane = body.split("RoutedExperts.output_gpu_lane = torch.zeros", 1)[1]
    shape = lane.split(")")[0]
    assert "max_batch_size" in shape, shape
    assert "self.hidden_size" in shape, shape


def test_the_device_half_is_told_to_keep_its_residual():
    launch = _body("_pool_decode_launch")
    sites = [c for c in ast.walk(launch)
             if isinstance(c, ast.Call) and isinstance(c.func, ast.Subscript)
             and isinstance(c.func.value, ast.Name)
             and c.func.value.id == "reduce_down"]
    assert sites, "the launch has no reduce_down"
    keywords = {k.arg for c in sites for k in c.keywords}
    assert {"gout_lane_ptr", "LANE"} <= keywords


def test_the_kernel_names_the_probe_reads_really_exist() -> None:
    """The probe reads reduce_down.fn; a wrapper would make it read nothing."""
    from lk_moe._hybrid_gemv_kernel import reduce_down

    assert "LANE" in inspect.signature(reduce_down.fn).parameters
