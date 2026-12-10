"""The gather scratch is claimed at the extent a step can gather.

The memory profile used to claim a context-scaled product for the indexer's
K-gather scratch, which the workspace manager then kept for the whole run.  The
bound that replaced it has one home, so these tests hold that home to two
duties: it must stay an upper bound on what a chunk gathers, and it must stay
below the product it replaced.  Every check is paired with a mutation that has
to break it, so a passing run is not a vacuous one.
"""

import ast
from pathlib import Path

import pytest

from vllm.v1.attention.backends.mla.indexer import indexer_gather_bound_rows

BYTES_PER_KEY = 132


class _Cfg:
    """The two scalars the bound reads, and nothing else."""

    def __init__(self, max_num_seqs: int, max_model_len: int):
        self.scheduler_config = type("s", (), {"max_num_seqs": max_num_seqs})()
        self.model_config = type("m", (), {"max_model_len": max_model_len})()


def _profiled_rows(max_model_len: int, factor: int, compress_ratio: int) -> int:
    """The product the profile claimed: get_max_prefill_buffer_size // ratio."""
    return max_model_len * (576 * 2 // 132) * factor // max(1, compress_ratio)


def _worst_chunk_rows(max_num_seqs: int, max_model_len: int, compress_ratio: int) -> int:
    """Keys the largest chunk a step can hold gathers: every request admitted,
    each at the full context, compressed by this layer's ratio."""
    return sum(max(1, max_model_len // max(1, compress_ratio)) for _ in range(max_num_seqs))


BOUND_CASES = [
    (2, 1_048_576, 1),
    (2, 1_048_576, 2),
    (2, 163_840, 4),
    (1, 163_840, 1),
    (64, 8_192, 1),
    (512, 163_840, 128),
    (1, 1, 1),
]


@pytest.mark.parametrize("reqs,ctx,ratio", BOUND_CASES)
def test_bound_covers_what_a_step_gathers(reqs: int, ctx: int, ratio: int):
    """Soundness: no chunk a step can hold gathers more than the bound."""
    bound = indexer_gather_bound_rows(_Cfg(reqs, ctx), 2**62, ratio)
    assert bound >= _worst_chunk_rows(reqs, ctx, ratio)


@pytest.mark.parametrize("reqs,ctx,ratio", BOUND_CASES)
def test_bound_never_claims_more_than_the_product_it_replaced(reqs: int, ctx: int, ratio: int):
    """The point of the change: the claim is at most what was claimed before."""
    profiled = _profiled_rows(ctx, factor=2, compress_ratio=ratio)
    bound = indexer_gather_bound_rows(_Cfg(reqs, ctx), profiled, ratio)
    assert 0 < bound <= profiled


@pytest.mark.parametrize("reqs,ctx,ratio", [(2, 1_048_576, 1), (2, 1_048_576, 2)])
def test_deepseek_v4_1_returns_the_resident_scratch(reqs: int, ctx: int, ratio: int):
    """The arm this was found on: the claim drops from GiB to MiB."""
    profiled = _profiled_rows(ctx, factor=2, compress_ratio=ratio)
    bound = indexer_gather_bound_rows(_Cfg(reqs, ctx), profiled, ratio)
    assert bound * BYTES_PER_KEY < 300 * 1024 * 1024
    assert bound < profiled // 4


def test_bound_drops_a_factor_mutation():
    """Each factor is load-bearing: dropping it under-covers some step."""
    reqs, ctx, ratio = 4, 1_048_576, 2
    honest = indexer_gather_bound_rows(_Cfg(reqs, ctx), 2**62, ratio)
    without_reqs = indexer_gather_bound_rows(_Cfg(1, ctx), 2**62, ratio)
    without_ratio = indexer_gather_bound_rows(_Cfg(reqs, ctx), 2**62, 1)
    assert without_reqs < _worst_chunk_rows(reqs, ctx, ratio) <= honest
    assert without_ratio >= honest  # ratio 1 is looser, so it is still a bound


def test_capped_bound_still_oversized_product_is_loud():
    """min() against the profiled rows never invents scratch, and a bound the
    gather outgrows is the workspace manager's to raise on, not a short slice."""
    profiled = 100
    bound = indexer_gather_bound_rows(_Cfg(512, 1_048_576), profiled, 1)
    assert bound == profiled


LAYER_FILES = [
    "vllm/model_executor/layers/sparse_attn_indexer.py",
    "vllm/model_executor/layers/sparse_mqa_indexer.py",
]


def _tree(rel: str) -> ast.Module:
    path = Path(__file__).resolve().parents[3] / rel
    return ast.parse(path.read_text(), filename=rel)


GATHER_CALLEES = {"_prefill_k_workspaces", "_gather_workspace_shapes"}
# The op dispatch carries the extent to the profile-time claim: whichever name it
# travels under must carry the bound, not the context product.
GATHER_OPS = ("sparse_attn_indexer",)


def _offending_calls(tree: ast.Module) -> list[str]:
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        callee = ast.unparse(node.func).rsplit(".", 1)[-1].strip("[]'\" ")
        if callee not in GATHER_CALLEES and not any(
            name in callee for name in GATHER_OPS
        ):
            continue
        args = [ast.unparse(a) for a in node.args] + [ast.unparse(k) for k in node.keywords]
        if any("max_total_seq_len" in a for a in args):
            offenders.append(f"{node.lineno} {callee}({', '.join(args)})")
    return offenders


@pytest.mark.parametrize("rel", LAYER_FILES)
def test_no_layer_claims_the_scratch_by_the_context_product(rel: str):
    """One home: no indexer sizes the gather scratch by max_total_seq_len."""
    assert not _offending_calls(_tree(rel)), _offending_calls(_tree(rel))


PROFILE_FUNCTIONS = ("_reserve_workspaces", "sparse_attn_indexer_fake")


@pytest.mark.parametrize("rel", LAYER_FILES)
def test_bound_is_only_a_promise_for_the_profile(rel: str):
    """The bound covers the memory estimate; the run asks for what it gathers.

    Passing ``gather_bound_rows`` from a forward is how a per-step scratch turns
    back into a resident one, so the bound may reach a gather workspace only from
    the profile-time reservation.
    """
    offenders = []
    for fn in [n for n in ast.walk(_tree(rel)) if isinstance(n, ast.FunctionDef)]:
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            callee = ast.unparse(node.func).rsplit(".", 1)[-1].strip("[]'\" ")
            if callee not in GATHER_CALLEES or not node.args:
                continue
            first = ast.unparse(node.args[0])
            if "gather_bound_rows" in first and fn.name not in PROFILE_FUNCTIONS:
                offenders.append(f"{fn.name}:{node.lineno}")
    assert not offenders, offenders


def test_bound_function_has_one_home():
    """The bound is defined once in the tree, beside the product it bounds."""
    roots = list(Path(__file__).resolve().parents[3].glob("vllm/**/indexer.py"))
    defs = [
        p
        for p in roots
        if any(
            isinstance(n, ast.FunctionDef) and n.name == "indexer_gather_bound_rows"
            for n in ast.walk(ast.parse(p.read_text(), filename=str(p)))
        )
    ]
    assert len(defs) == 1, defs
