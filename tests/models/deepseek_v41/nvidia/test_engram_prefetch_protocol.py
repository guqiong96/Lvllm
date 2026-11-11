# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The NVIDIA Engram must speak the base class's prefetch protocol.

The vendored NVIDIA subclass overrode the whole lookup pipeline back when the
base ran the lookup inline. The base has since moved to an event protocol
(_start_prefetch records _prefetch_done, _ready_rows waits on that event), and
the overrides were never adapted: they pass a *stream* to _finish_prefetch
where the base passes an *event*, so the first host-table forward died with
"'Event' object has no attribute 'record_event'" (measured 2026-11-11, on the
2x5060 Ti boot -- reachable only now that cpu_offload actually reaches the
allocation).

_ready_rows is the functional repro: it needs no model, only the two handles
the prefetch protocol leaves behind. The identity test is the invariant, and
_create_embedding is the control that keeps the identity comparison honest --
it is a real override, so the test pair distinguishes inherited from overridden.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v41.common import engram as common
from vllm.models.deepseek_v41.nvidia import engram as nvidia

PREFETCH_PROTOCOL = (
    "_init_staging",
    "prepare_embeddings",
    "_start_prefetch",
    "_finish_prefetch",
    "_ready_rows",
)


@pytest.mark.parametrize("name", PREFETCH_PROTOCOL)
def test_nvidia_engram_inherits_the_base_protocol(name):
    assert getattr(nvidia.Engram, name) is getattr(common.Engram, name), (
        f"nvidia.Engram overrides {name} again: the base owns the prefetch "
        "protocol and an override must match its stream/event contract"
    )


def test_the_identity_comparison_has_teeth():
    # Control for the test above: an override really does break the identity,
    # so the assertion above is not passing because nothing is ever overridden.
    assert nvidia.Engram._create_embedding is not common.Engram._create_embedding


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the prefetch handles are CUDA objects"
)
def test_ready_rows_waits_on_the_event_not_a_stream():
    """Functional repro of the "'Event' object has no attribute 'record_event'" abort."""
    eng = object.__new__(nvidia.Engram)
    stream = torch.cuda.Stream()
    done = torch.cuda.Event()
    done.record(torch.cuda.current_stream())
    eng._prefetch_stream = stream
    eng._prefetch_done = done
    eng.staged_rows = torch.zeros(8, 1, 4, dtype=torch.bfloat16)
    eng.embed_tokens = SimpleNamespace(dp_size=1, tp_size=1, n_hash_cols=1)

    rows = nvidia.Engram._ready_rows(eng, 4)
    assert rows.shape == (4, 1, 4)
    assert rows.data_ptr() == eng.staged_rows.data_ptr()


def test_create_embedding_forwards_the_placement_flags(monkeypatch):
    captured: dict = {}

    def fake_embedding(*args, **kwargs):
        captured["args"] = args
        captured.update(kwargs)
        return "table"

    monkeypatch.setattr(nvidia, "ParallelEngramEmbedding", fake_embedding)
    config = SimpleNamespace(cpu_offload=True, dp_shared_memory=False, use_thp=True)
    monkeypatch.setattr(
        nvidia, "get_current_vllm_config", lambda: SimpleNamespace(engram_config=config)
    )
    layout = SimpleNamespace(num_embeddings=[1000], head_dim=256, primes=[[(4, 2)]])

    assert nvidia.Engram._create_embedding(None, layout, 0) == "table"
    assert captured["args"] == (1000, 256, (4, 2))
    assert captured["cpu_offload"] is True
    assert captured["dp_shared_memory"] is False
    assert captured["use_thp"] is True

    # Control: flipping the config flips what gets forwarded, so the test above
    # cannot pass by forwarding a constant.
    captured.clear()
    config.cpu_offload = False
    config.use_thp = False
    nvidia.Engram._create_embedding(None, layout, 0)
    assert captured["cpu_offload"] is False
    assert captured["use_thp"] is False
