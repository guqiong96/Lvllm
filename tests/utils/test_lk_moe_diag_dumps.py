# SPDX-License-Identifier: Apache-2.0
"""The steady-state log line carries the throughput and spec-decode numbers only.

Every [tag] state dump ([qsa-dump], [split], [ckpt], ...) starts its module-level
print counter through one switch, so a normal boot is quiet and a diagnosis run
turns the same dumps back on with LK_DIAG_DUMPS=1.  The budgets are read in a
subprocess because they are computed at import time.

The second case is the control for the first: it shows the counters are real
budgets rather than a permanent zero, which would pass the quiet case too.
"""

import os
import subprocess
import sys

import pytest

# module to import -> {counter name: budget with the switch on}
DUMPS = {
    "vllm.v1.core.sched.scheduler": {"_HIT_LOG_LEFT": 20, "_SPLIT_LOG_LEFT": 60},
    "vllm.v1.worker.utils": {"_SC_PLAN_DUMP_LEFT": 60},
    "vllm.v1.attention.backends.gdn_attn": {"_GDN_STATE_DUMP_LEFT": 60},
    # The [state-copy] probe reads device memory per request, so its budget is
    # a switch question like every other dump's, not a constant.
    "vllm.v1.worker.mamba_utils": {"_STATE_VERIFY_LEFT": 24},
    "vllm.v1.worker.gpu.model_states.mamba_hybrid": {"_MAMBA_ALIGN_DUMP_LEFT": 60},
    "vllm.model_executor.layers.mamba.checkpoint": {
        "_CKPT_DUMP_LEFT": 40,
        "_CKPT_WHY_LEFT": 10,
    },
    "vllm.models.qwen4_exp.common.qsa_indexer": {
        "_COMP_DUMP_LEFT": 12,
        "_QSA_WRITE_DUMP_LEFT": 40,
    },
    # qsa.py reaches its own package through model.py, so it is imported that way.
    "vllm.models.qwen4_exp.nvidia.qsa": {"_DUMP_LEFT": 60},
}

_READER = """
import importlib, sys
specs = {specs!r}
if any(m == {qsa!r} for m, _ in specs):
    # qsa.py reaches its package through model.py; importing it first would hit
    # the package's own import cycle.
    importlib.import_module("vllm.models.qwen4_exp.nvidia.model")
for module, names in specs:
    mod = importlib.import_module(module)
    for name in names:
        value = getattr(mod, name)
        print("{{}}={{}}".format(name, value[0] if isinstance(value, list) else value))
"""


def _read_counters(monkeypatch, knob_on: bool) -> dict[str, int]:
    env = dict(os.environ)
    env.pop("LK_DIAG_DUMPS", None)
    env["CUDA_VISIBLE_DEVICES"] = ""
    if knob_on:
        env["LK_DIAG_DUMPS"] = "1"
    specs = [(m, sorted(n)) for m, n in DUMPS.items()]
    qsa = "vllm.models.qwen4_exp.nvidia.qsa"
    code = _READER.format(specs=specs, qsa=qsa)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    if proc.returncode != 0:
        pytest.fail(f"counter reader failed:\n{proc.stdout[-2000:]}\n"
                    f"{proc.stderr[-2000:]}")
    values = {}
    for line in proc.stdout.splitlines():
        if "=" in line and not line.startswith(("INFO", "WARNING")):
            name, _, raw = line.partition("=")
            if name.strip() in {n for names in DUMPS.values() for n in names}:
                values[name.strip()] = int(raw)
    expected = {n for names in DUMPS.values() for n in names}
    assert set(values) == expected, f"counters missing: {expected - set(values)}"
    return values


def test_no_state_dump_prints_without_the_switch(monkeypatch):
    for name, value in _read_counters(monkeypatch, knob_on=False).items():
        assert value == 0, f"{name} = {value}: a dump is armed in a normal boot"


def test_the_switch_arms_every_documented_budget(monkeypatch):
    values = _read_counters(monkeypatch, knob_on=True)
    for module, names in DUMPS.items():
        for name, budget in names.items():
            assert values[name] == budget, (
                f"{name} armed with {values[name]}, its documented budget is "
                f"{budget}: a dump that cannot be turned back on is not a "
                f"diagnostic ({module})")
