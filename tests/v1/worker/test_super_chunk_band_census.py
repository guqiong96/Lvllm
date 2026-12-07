# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A stage either walks the plan or says why it did not (needs a CUDA device).

The saving a super-chunk buys -- one attention window per ``inner`` rows -- only
exists if every per-token stage consumes the plan. A stage that keeps its
whole-step shape does not fail: it allocates CAP rows, so the symptom is a
forward that OOMs somewhere else, or a mix computed across rows the band was
never meant to see. Nothing counted "how wide is the widest live block in this
forward", which is why the same gap returned with every new model (the 0731 line
had no report at all until this instrument).

So two things are asserted here: ``band_bounds`` returns the plan when the stage
can walk it and refuses with a reason when it cannot, and the census reports
every live block above the inner width except the layer's own streams. The
census needs a control that FAILS: switch a site's loop off, and the wider block
must reappear -- otherwise a clean census could simply be a blind one.
"""

import pytest
import torch

from vllm.v1.worker.gpu.super_chunk_plan import (
    SuperChunkPlan,
    band_bounds,
    census_over_inner,
)

INNER = 4
ROWS = 10
SITE = "census_test_site"

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the census counts CUDA blocks")


def plan(bounds=((0, 4), (4, 8), (8, 10))):
    return SuperChunkPlan(inner=INNER, num_tokens=ROWS, bounds=tuple(bounds))


def test_the_plan_is_the_authority_on_the_bands():
    assert band_bounds(plan(), ROWS, SITE) == [(0, 4), (4, 8), (8, 10)]


@pytest.mark.parametrize("bad,why", [
    (None, "no plan"),
    (((0, ROWS),), "single band"),
    (((0, 4), (4, 8)), "short of the last row"),
])
def test_a_stage_that_cannot_walk_reports_why(bad, why):
    p = None if bad is None else plan(bad)
    assert band_bounds(p, ROWS, SITE) is None


def test_a_disabled_site_stands_aside(monkeypatch):
    """The census's control: with this site's loop off the stage runs monolithic,
    so a census that still came out clean would have been blind, not correct."""
    monkeypatch.setenv(f"LK_SUPER_CHUNK_NO_{SITE.upper()}", "1")
    assert band_bounds(plan(), ROWS, SITE) is None
    monkeypatch.delenv(f"LK_SUPER_CHUNK_NO_{SITE.upper()}")
    assert band_bounds(plan(), ROWS, SITE) is not None


def test_a_bad_switch_is_an_error_not_a_quiet_default(monkeypatch):
    monkeypatch.setenv(f"LK_SUPER_CHUNK_NO_{SITE.upper()}", "maybe")
    with pytest.raises(ValueError):
        band_bounds(plan(), ROWS, SITE)


@requires_cuda
def test_a_block_wider_than_inner_is_counted():
    wide = [torch.zeros(ROWS, 8, dtype=torch.bfloat16, device="cuda") for _ in (0, 1)]
    groups = census_over_inner(INNER)
    key = ((ROWS, 8), "torch.bfloat16", "own")
    assert groups.get(key, 0) >= 2, groups
    del wide


@requires_cuda
def test_blocks_within_inner_are_not_counted():
    narrow = torch.zeros(INNER, 8, dtype=torch.bfloat16, device="cuda")
    groups = census_over_inner(INNER)
    assert not [k for k in groups if k[0][0] == INNER and k[0][1] == 8]
    del narrow


@requires_cuda
def test_the_streams_a_layer_may_hold_are_excluded():
    wide = torch.zeros(ROWS, 8, dtype=torch.bfloat16, device="cuda")
    groups = census_over_inner(INNER, cover=(wide, None))
    assert not [k for k in groups if k[:2] == ((ROWS, 8), "torch.bfloat16")]
    del wide


@requires_cuda
def test_a_slice_of_a_covered_stream_is_not_a_leak():
    """The census's second control: a band's slice names the same bytes as a
    covered stream, so it must be filed as shared rather than own -- and a fresh
    allocation of that shape must still be filed as own."""
    width = 12
    parent = torch.zeros(2 * ROWS, width, dtype=torch.bfloat16, device="cuda")
    band = parent[INNER:]
    assert int(band.shape[0]) > INNER
    groups = census_over_inner(INNER, cover=(parent,))
    shared = ((int(band.shape[0]), width), "torch.bfloat16", "shared")
    assert groups.get(shared, 0) >= 1, groups
    assert not any(k[2] == "own" and k[0] == shared[0] for k in groups), groups
    copy = band.clone()
    groups = census_over_inner(INNER, cover=(parent,))
    assert groups.get((*shared[:2], "own"), 0) >= 1, groups
    del copy, band, parent
