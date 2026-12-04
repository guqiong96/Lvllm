# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What a component reserves on purpose must be booked at the site that books it.

The gather staging is the one reservation vLLM declares to the VRAM ledger: it
exists only for tp>1, its owner is a plain attribute, and 12-04's boot refused
over exactly this kind of buffer nobody could name. So the site (not just the
ledger machinery) is gated: the name, the bytes, the tp==1 silence, and the
fact that no second site declares anything no gate covers.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import vllm
from vllm.utils import lk_gather_home
from vllm.utils import vram_ledger
from vllm.utils.lk_gather_home import GatherHome

HIDDEN = 8
ROWS = 64
# The only production declare site, relative to the vllm package root.
DECLARED_SITES = {"utils/lk_gather_home.py"}


@pytest.fixture
def nothing_declared():
    saved = list(vram_ledger._declared)
    vram_ledger._declared.clear()
    yield vram_ledger._declared
    vram_ledger._declared[:] = saved


def build(name: str, tp: int, monkeypatch) -> GatherHome:
    # Width only matters through staging_rows = min(STAGING_ROWS, width); keep
    # the tier off so the row count is what the constructor is handed.
    monkeypatch.delenv("LK_MOE_HYBRID_ENABLED", raising=False)
    monkeypatch.delenv("LK_GPU_PREFILL_SUB_M", raising=False)
    with (
        patch(
            "vllm.distributed.get_tensor_model_parallel_world_size",
            return_value=tp,
        ),
        patch(
            "vllm.distributed.get_tp_group",
            return_value=SimpleNamespace(device_group=None),
        ),
    ):
        return GatherHome(
            name, (HIDDEN,), HIDDEN // tp, ROWS, torch.float32, torch.device("cpu")
        )


def test_the_staging_is_booked_under_the_home_name(nothing_declared, monkeypatch):
    home = build("mtp.fc_hidden", 2, monkeypatch)
    assert home.staging is not None
    entries = list(nothing_declared)
    assert len(entries) == 1, f"the home declared {len(entries)} reservations"
    name, nbytes, ptr = entries[0]
    assert name == "mtp.fc_hidden gather staging", (
        f"the booking must say whose staging it is, not {name!r}")
    assert nbytes == home.staging.numel() * home.staging.element_size()
    assert nbytes == home.tp * home.staging_rows * home.local * 4
    assert ptr == home.staging.data_ptr(), "the booking must identify this buffer"


def test_one_rank_needs_no_staging_and_books_nothing(nothing_declared, monkeypatch):
    home = build("mtp.fc_hidden", 1, monkeypatch)
    assert home.staging is None
    assert not nothing_declared, "tp==1 booked a staging that does not exist"


def test_the_declaration_sites_are_the_ones_gated():
    root = Path(vllm.__file__).parent
    sites: set[str] = set()
    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(errors="replace"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "declare"
                and getattr(node.func.value, "id", "") == "vram_ledger"
            ):
                sites.add(str(path.relative_to(root)))
    assert sites == DECLARED_SITES, (
        "a reservation was booked from a site no gate covers: "
        f"{sorted(sites ^ DECLARED_SITES)}")


def test_the_sites_are_not_vacuously_found():
    # Control for the scan above: it reports the real site, so its emptiness
    # elsewhere means "nothing declared", not "nothing scanned".
    source = (
        (Path(vllm.__file__).parent / "utils" / "lk_gather_home.py").read_text()
    )
    assert "vram_ledger.declare(" in source
    assert lk_gather_home.STAGING_ROWS >= 1
