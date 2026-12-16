# SPDX-License-Identifier: Apache-2.0
"""The shared pool-decode buffers grow; they are never shrunk (no GPU needed).

Every pooled layer -- target and draft alike -- shares these process-wide
buffers, and the kernels address them with the GEOMETRY OF THE LAUNCH, not the
tensor's nominal shape (hpart is read as a compact (NGK, n_slots, 2I) view of
the pointer). So the only sound sizing rule compares dimensions one by one and
only ever raises them. The rule this replaced reallocated hpart and gout_part
whenever the newest layer's shape differed: the dspark draft (k=3, 36 rows)
shrank what the target (k=6, 72 rows) had opened, and the next two-request
verify batch wrote past the end of buffers the target still addressed.
"""

import pytest

import vllm.model_executor.layers.fused_moe.routed_experts as routed_experts

torch = pytest.importorskip("torch")
RoutedExperts = routed_experts.RoutedExperts

SHARED = ("pool_hbuf", "pool_gout", "pool_gout_lane", "pool_hpart",
          "pool_gout_part", "pool_slot_tab", "pool_gathered_ids",
          "pool_gathered_weights")


@pytest.fixture(autouse=True)
def clean_buffers():
    saved = {n: getattr(RoutedExperts, n, None) for n in SHARED}
    for n in SHARED:
        if hasattr(RoutedExperts, n):
            delattr(RoutedExperts, n)
    yield
    for n, t in saved.items():
        if hasattr(RoutedExperts, n):
            delattr(RoutedExperts, n)
        if t is not None:
            setattr(RoutedExperts, n, t)


def grow(name, shape, **kw):
    RoutedExperts._pool_shared_grow(name, shape, "cpu", **kw)
    return getattr(RoutedExperts, name)


def test_the_first_layer_gets_the_shape_it_asks_for():
    grew = grow("pool_hpart", (8, 72, 64))
    assert grew.shape == (8, 72, 64)


def test_the_draft_layer_cannot_shrink_what_the_target_opened():
    """The regression itself: target (NGK=8, rows=72) then the dspark draft
    (rows=36).  The control spells out that the OLD rule -- reallocate on any
    shape difference -- really did move the buffer here, so the identity check
    below is a verdict and not a tautology."""
    first = grow("pool_hpart", (8, 72, 64))
    smaller = (8, 36, 64)
    old_rule_reallocs = smaller != tuple(first.shape)
    assert old_rule_reallocs, "scenario is one the old rule mishandled"
    after = grow("pool_hpart", smaller)
    assert after is first
    assert tuple(after.shape) == (8, 72, 64)


def test_a_later_layer_raises_any_single_dimension_it_needs():
    """Dimensions are checked one by one, so a wider I or a bigger NGK moves
    the buffer even when every OTHER dimension already fits."""
    first = grow("pool_hpart", (8, 72, 64))
    taller = grow("pool_hpart", (16, 72, 64))
    assert tuple(taller.shape) == (16, 72, 64) and taller is not first
    wide = grow("pool_gout_part", (72, 128))
    wider = grow("pool_gout_part", (72, 256))
    assert tuple(wider.shape) == (72, 256) and wider is not wide


def test_the_grown_slot_table_arrives_cleared_to_minus_one():
    """A grown row that reads slot 0 instead of -1 hands an unmapped expert the
    first slot's weights; zeros are the wrong fill for this buffer."""
    tab = grow("pool_slot_tab", (36,), fill=-1, dtype=torch.int32)
    assert tab.dtype == torch.int32
    assert (tab == -1).all()
    grown = grow("pool_slot_tab", (72,), fill=-1, dtype=torch.int32)
    assert grown.shape == (72,) and (grown == -1).all()
