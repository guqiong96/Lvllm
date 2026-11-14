# SPDX-License-Identifier: Apache-2.0
"""Offline gate for the LK_VRAM_LEDGER sites that name an unattributed boot.

Both tests carry a control that must NOT be attributed, so a pass means the
attribution logic actually discriminates and is not printing everything twice.
Run with `pytest --noconftest` on a box whose tests/conftest.py needs tblib.
"""

import io
import os
import contextlib

import pytest

torch = pytest.importorskip("torch")

from vllm.utils import vram_ledger  # noqa: E402

MIB = 1024**2


@pytest.fixture
def ledger_on(monkeypatch):
    """Fresh env + fresh one-shot bookkeeping for one call."""
    monkeypatch.setenv("LK_VRAM_LEDGER", "1")
    vram_ledger._seen.clear()


class _DraftProposer:
    """Class name matters: owners() only descends into spec-shaped holders."""

    def __init__(self, hidden):
        self.hidden = hidden


class _Model:
    def __init__(self, weight):
        self.weight = torch.nn.Parameter(weight)

    def named_parameters(self, *args, **kwargs):
        yield "layers.0.weight", self.weight

    def named_buffers(self, *args, **kwargs):
        return iter(())


class _Runner:
    def __init__(self, step_buf, model, drafter):
        self.model = model
        self.drafter = drafter
        self.step_buf = step_buf


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_owners_names_holders_and_leaves_the_rest_unowned(ledger_on):
    dev = "cuda"
    # 12 MiB each and min_mib=8: the point is attribution, not size, and the box's
    # other GPUs may be holding production services.
    step_buf = torch.zeros(12 * MIB // 4, dtype=torch.float32, device=dev)
    draft_hidden = torch.zeros(12 * MIB // 4, dtype=torch.float32, device=dev)
    model_weight = torch.zeros(12 * MIB // 4, dtype=torch.float32, device=dev)
    # Deliberately held by nobody the walker can reach: must come out `unowned`.
    stray = torch.zeros(12 * MIB // 4, dtype=torch.float32, device=dev)

    runner = _Runner(step_buf, _Model(model_weight), _DraftProposer(draft_hidden))

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        vram_ledger.owners(runner, min_mib=8)
    text = out.getvalue()

    assert "runner.step_buf" in text, text
    assert "runner.drafter.hidden" in text, text
    assert "model.layers.0.weight" in text, text
    assert "unowned" in text, text
    # Control: attribution is not just "print every tensor as a name".
    assert text.count("unowned") >= 1
    assert "stray" not in text, text

    del step_buf, draft_hidden, model_weight, stray, runner


def test_budget_residual_is_an_identity_with_a_quiet_small_case(ledger_on):
    GiB = 1024**3

    def run(consumed, weights, non_torch):
        out = io.StringIO()
        vram_ledger._seen.clear()
        with contextlib.redirect_stdout(out):
            vram_ledger.budget(
                rank=0,
                total_consumed=consumed * GiB,
                weights=weights * GiB,
                non_torch=non_torch * GiB,
                headroom=1 * GiB,
                cudagraphs=0,
                requested=14 * GiB,
                kv=2 * GiB,
                live_baseline=1 * GiB,
                live_now=(weights + 3) * GiB,
            )
        return out.getvalue()

    big = run(consumed=12, weights=7, non_torch=1)
    assert "residual=4.00" in big, big
    assert "unattributed" in big, big

    # Control: the marker must stay off when nothing is unattributed, otherwise
    # the warning line says nothing.
    small = run(consumed=8, weights=7, non_torch=1)
    assert "residual=0.00" in small, small
    assert "unattributed" not in small, small


def test_sites_are_silent_without_the_env(monkeypatch):
    monkeypatch.delenv("LK_VRAM_LEDGER", raising=False)
    vram_ledger._seen.clear()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        vram_ledger.gate("x", "because")
        vram_ledger.plan(rows=1, inner=1, slices=1)
        vram_ledger.step(tokens=1, seq_max=None)
    assert out.getvalue() == ""
    assert os.environ.get("LK_VRAM_LEDGER") is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_an_object_that_refuses_data_ptr_does_not_cost_the_boot(ledger_on):
    """Regression: torch.compile leaves FakeTensor/FunctionalTensor in gc, and
    ``data_ptr()`` RAISES on them.  The first version of owners() called it
    before any guard and took down determine_available_memory on both ranks."""

    class _Refusing(torch.Tensor):
        def data_ptr(self, *args, **kwargs):
            raise RuntimeError("Cannot access data pointer of Tensor")

    kept = []
    step_buf = torch.zeros(12 * MIB // 4, dtype=torch.float32, device="cuda")
    kept.append(step_buf.as_subclass(_Refusing))
    runner = _Runner(step_buf, _Model(torch.zeros(1)), None)

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        vram_ledger.owners(runner, min_mib=8)  # must not raise
    text = out.getvalue()
    assert "unavailable" not in text, text
    assert "runner.step_buf" in text, text  # the walk continued past the booby trap

    # Control: the pre-fix loop -- data_ptr() before any guard -- really does
    # raise on this object, so the assertions above are not vacuous.
    def pre_fix_loop(objs):
        for obj in objs:
            if not isinstance(obj, torch.Tensor) or obj.data_ptr() in set():
                continue
            return obj

    with pytest.raises(RuntimeError):
        pre_fix_loop(kept)

    del kept, step_buf, runner


def test_a_broken_runner_is_reported_not_raised(ledger_on, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("walk blew up")

    monkeypatch.setattr(vram_ledger, "_owners_inner", boom)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        vram_ledger.owners(object())
    assert "unavailable" in out.getvalue()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_tensors_held_only_as_module_attributes_are_named(ledger_on):
    """lk_moe's expert buffers are plain attributes, not parameters or buffers.
    Without the named_modules() scan they read as `unowned`, which is where a
    resident multi-GiB cache would hide behind a clean-looking weight account."""

    class _Experts(torch.nn.Module):
        def __init__(self, buf):
            super().__init__()
            self.gpu_resident = buf  # plain attribute, no Parameter/buffer

    class _Layer(torch.nn.Module):
        def __init__(self, buf, pool):
            super().__init__()
            self.mlp = _Experts(buf)
            self.pool = list(pool)

    class _Net(torch.nn.Module):
        def __init__(self, buf, pool):
            super().__init__()
            self.layers = torch.nn.ModuleList([_Layer(buf, pool)])

    class _RunnerWithNet:
        def __init__(self, model):
            self.model = model

    buf = torch.zeros(12 * MIB // 4, dtype=torch.float32, device="cuda")
    pool = [torch.zeros(12 * MIB // 4, dtype=torch.float32, device="cuda")]
    stray = torch.zeros(12 * MIB // 4, dtype=torch.float32, device="cuda")
    net = _Net(buf, pool)
    del buf, pool

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        vram_ledger.owners(_RunnerWithNet(net), min_mib=8)
    text = out.getvalue()
    assert "model.layers.0.mlp.gpu_resident" in text, text
    assert "model.layers.0.pool[0]" in text, text
    # Control: reachable-but-unattributed stays unowned, so the two lines above
    # come from the attribute scan and not from naming everything.
    assert "unowned" in text, text
    del stray, net
