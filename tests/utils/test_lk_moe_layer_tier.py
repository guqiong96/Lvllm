# SPDX-License-Identifier: Apache-2.0
"""Which tier a layer lands in -- including a draft (MTP/NextN) layer.

vLLM numbers layers CONTINUOUSLY: qwen38's main stack is 0..47 and the draft is
layer 48, which is why the boot log names it `mtp.layers.48.mlp.experts`.  One
table, LK_GPU_RESIDENT_MOE_LAYERS, therefore addresses draft layers exactly, and
the per-role tables (SPEC / MTP / DSPARK, which belong to sglang's per-role
numbering) must not shadow it.

This is the gate for the qwen38 MTP memory account.  Before the fix,
`is_lk_moe_gpu_resident_layer` answered before reading that table:

    if model_type != "main":
        return True

so the draft's whole 512-expert MoE image stayed on a 15.52 GiB card whatever
the recipe asked for: residual 3.64 GiB, KV gate capping the mirror at
70,400 tokens against lsglang's 130,432 on the same hardware.

Proof both branches were live, from the boot log and from the function itself
under the recipe's own environment:

    language_model.model.layers.48.mlp.experts   model_type=main  -> False  [CPU]
    mtp.layers.48.mlp.experts                    model_type=mtp   -> True   [GPU]

Run with `pytest --noconftest` on a box whose tests/conftest.py needs tblib.
"""

import pytest

from vllm.utils import lk_moe_env
from vllm.utils.lk_moe_env import (
    is_lk_gpu_prefill_enabled,
    is_lk_moe_cpu_layer,
    is_lk_moe_gpu_prefill_layer,
    is_lk_moe_gpu_resident_layer,
)

MAIN = "language_model.model.layers.{i}.mlp.experts"
DRAFT = "mtp.layers.{i}.mlp.experts"

# qwen38-5060Ti: main is 0..47, so the draft's continuous id is 48.
DRAFT_ID = 48


@pytest.fixture(autouse=True)
def recipe(monkeypatch):
    """The 2x5060Ti production recipe's layer-placement knobs."""
    monkeypatch.setenv("LK_MOE_HYBRID_ENABLED", "1")
    monkeypatch.setenv("LK_GPU_RESIDENT_MOE_LAYERS", "")
    monkeypatch.delenv("LK_GPU_RESIDENT_MOE_LAYERS_SPEC", raising=False)
    monkeypatch.delenv("LK_GPU_RESIDENT_MOE_LAYERS_MTP", raising=False)
    monkeypatch.delenv("LK_GPU_RESIDENT_MOE_LAYERS_DSPARK", raising=False)
    monkeypatch.setenv("LK_GPU_PREFILL_MIN_TOKENS", "1024")
    monkeypatch.setenv("LK_POOL_SLOTS", "16")
    saved = (
        list(lk_moe_env._pool_main_layers),
        list(lk_moe_env._pool_draft_layers),
        dict(lk_moe_env._pool_ids),
    )
    lk_moe_env._pool_main_layers.clear()
    lk_moe_env._pool_draft_layers.clear()
    lk_moe_env._pool_ids.clear()
    yield
    lk_moe_env._pool_main_layers[:] = saved[0]
    lk_moe_env._pool_draft_layers[:] = saved[1]
    lk_moe_env._pool_ids.clear()
    lk_moe_env._pool_ids.update(saved[2])


def test_empty_table_respects_nothing_including_the_draft():
    assert is_lk_moe_gpu_resident_layer(MAIN.format(i=0)) is False
    assert is_lk_moe_gpu_resident_layer(MAIN.format(i=47)) is False
    # The point: the draft is governed by the same empty table.
    assert is_lk_moe_gpu_resident_layer(DRAFT.format(i=DRAFT_ID)) is False, (
        "draft is GPU-resident although the table lists nothing"
    )
    # Control on the other side of the same switch: with lk_moe off, everything
    # is resident, draft included.
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("LK_MOE_HYBRID_ENABLED", "0")
    assert is_lk_moe_gpu_resident_layer(DRAFT.format(i=DRAFT_ID)) is True
    monkeypatch.undo()


def test_the_continuous_table_addresses_the_draft_by_its_own_id(monkeypatch):
    monkeypatch.setenv("LK_GPU_RESIDENT_MOE_LAYERS", f"0-47")
    # Control: main layers are resident under that range...
    assert is_lk_moe_gpu_resident_layer(MAIN.format(i=0)) is True
    assert is_lk_moe_gpu_resident_layer(MAIN.format(i=47)) is True
    # ...and it does NOT cover the draft, whose id is 48.
    assert is_lk_moe_gpu_resident_layer(DRAFT.format(i=DRAFT_ID)) is False
    monkeypatch.setenv("LK_GPU_RESIDENT_MOE_LAYERS", "48")
    assert is_lk_moe_gpu_resident_layer(DRAFT.format(i=DRAFT_ID)) is True
    # Control: naming the draft alone must not drag a main layer in.
    assert is_lk_moe_gpu_resident_layer(MAIN.format(i=0)) is False


def test_role_tables_do_not_shadow_the_continuous_table(monkeypatch):
    """SPEC/MTP/DSPARK are sglang-side numbering; they must not apply here."""
    monkeypatch.setenv("LK_GPU_RESIDENT_MOE_LAYERS_SPEC", str(DRAFT_ID))
    monkeypatch.setenv("LK_GPU_RESIDENT_MOE_LAYERS_MTP", str(DRAFT_ID))
    assert is_lk_moe_gpu_resident_layer(DRAFT.format(i=DRAFT_ID)) is False, (
        "a role table written in per-role numbering overrode the continuous one"
    )
    # Control: the continuous table still works while the role tables are set.
    monkeypatch.setenv("LK_GPU_RESIDENT_MOE_LAYERS", "48")
    assert is_lk_moe_gpu_resident_layer(DRAFT.format(i=DRAFT_ID)) is True


def test_draft_reaches_the_gpu_prefill_tier_gate():
    assert is_lk_gpu_prefill_enabled() is True
    assert is_lk_moe_gpu_prefill_layer(MAIN.format(i=0)) is True  # control
    assert is_lk_moe_gpu_prefill_layer(DRAFT.format(i=DRAFT_ID)) is True, (
        "the draft has no tier at all: residency no longer forces it onto the "
        "GPU, so it must reach the tier gate like every other layer"
    )


def test_a_resident_layer_is_not_also_claimed_by_the_tier(monkeypatch):
    monkeypatch.setenv("LK_GPU_RESIDENT_MOE_LAYERS", f"0-{DRAFT_ID}")
    assert is_lk_moe_gpu_prefill_layer(MAIN.format(i=0)) is False  # control
    assert is_lk_moe_gpu_prefill_layer(DRAFT.format(i=DRAFT_ID)) is False
    assert is_lk_moe_cpu_layer(DRAFT.format(i=DRAFT_ID)) is False


def test_pool_membership_is_the_registry_not_a_role_test():
    """lk_moe 2.9.x: a draft is a cache member exactly like a main layer -- one
    more cell of the same B -- so membership is settled by registration, which
    skips residents, and not by the role."""
    lk_moe_env.regist_lk_pool_member(MAIN.format(i=0), "main")
    lk_moe_env.regist_lk_pool_member(DRAFT.format(i=DRAFT_ID), "mtp")
    assert lk_moe_env.is_lk_pool_layer(MAIN.format(i=0)) is True
    assert lk_moe_env.is_lk_pool_layer(DRAFT.format(i=DRAFT_ID)) is True
    # Control: a layer nobody registered is not a member.
    assert lk_moe_env.is_lk_pool_layer(MAIN.format(i=47)) is False


def test_envs_exposes_the_tier_rule_rather_than_a_second_copy():
    # vllm.envs composed the tier decision a second time, and that copy was
    # reachable only from callers that asked vllm.envs directly.
    import ast
    import inspect
    from pathlib import Path

    import vllm.envs as vllm_envs

    tree = ast.parse(Path(inspect.getfile(vllm_envs)).read_text())
    for name in (
        "is_lk_moe_gpu_prefill_layer",
        "is_lk_moe_cpu_layer",
        "is_lk_moe_gpu_resident_layer",
    ):
        fn = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == name
        )
        sources = {
            n.module
            for n in ast.walk(fn)
            if isinstance(n, ast.ImportFrom) and n.level == 0
        }
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
        assert sources == {"vllm.utils.lk_moe_env"}, (
            f"{name} no longer asks the leaf for its answer: {sorted(sources)}")
        assert len(calls) == 1, (
            f"{name} derives an answer as well as delegating it")
