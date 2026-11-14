# SPDX-License-Identifier: Apache-2.0
"""One-shot GPU memory ledger, so the qwen3.8-class memory account closes in
ONE boot instead of one boot per guess.

Turn it on with ``LK_VRAM_LEDGER=1``. Every line is prefixed ``[vram]`` and
every number is GiB with two decimals, so the four sites add up by inspection::

    budget      = total x util
    budget      = weights + non_torch + transient_headroom + cudagraphs + KV
    tail        = total - budget              <- the only reserve a step can use
    usable now  = tail + (peak at profile - peak at serving)

Four print sites, all one-shot per key (no per-step spam):

* :func:`boot`   -- the static identity, from ``determine_available_memory``;
* :func:`dummy`  -- what width the profile run actually measured (a step whose
  ``seq_len`` equals its own width cannot see a context-scaled workspace);
* :func:`plan`   -- the super-chunk geometry of a real step (rows / inner / slices);
* :func:`step`   -- a real forward: rows, longest context, live peak and
  fragmentation, which is what ``tail`` must cover.

Nothing here allocates, synchronises or changes behaviour.
"""

from __future__ import annotations

import os

_GiB = 1024**3

_seen: set[str] = set()


def enabled() -> bool:
    return os.environ.get("LK_VRAM_LEDGER", "0") == "1"


def _once(key: str) -> bool:
    if key in _seen:
        return False
    _seen.add(key)
    return True


def _gib(value: float) -> str:
    return f"{value / _GiB:.2f}"


def _live() -> tuple[float, float, float]:
    """(allocated, reserved, peak_allocated) in GiB, torch's own view."""
    import torch

    if not torch.cuda.is_available():
        return (0.0, 0.0, 0.0)
    return (
        torch.cuda.memory_allocated() / _GiB,
        torch.cuda.memory_reserved() / _GiB,
        torch.cuda.max_memory_allocated() / _GiB,
    )


def boot(
    *,
    rank: int,
    total: int,
    util: float,
    budget: int,
    weights: int,
    non_torch: int,
    transient_headroom: int,
    cudagraphs: int,
    graphs_applied: bool,
    kv: int,
    tail: int,
    free_now: int,
) -> None:
    """The static identity, plus the two checks the reader needs to do on it."""
    if not enabled():
        return
    accounted = (
        weights
        + non_torch
        + transient_headroom
        + (cudagraphs if graphs_applied else 0)
        + kv
    )
    gap = budget - accounted
    print(
        f"[vram] boot r{rank}: total={_gib(total)} util={util:.3f} "
        f"budget={_gib(budget)} | weights={_gib(weights)} "
        f"non_torch={_gib(non_torch)} act_head={_gib(transient_headroom)} "
        f"graphs={_gib(cudagraphs)}"
        f"{'' if graphs_applied else ' (not counted)'} kv={_gib(kv)} "
        f"=> accounted={_gib(accounted)} unaccounted={_gib(gap)}",
        flush=True,
    )
    print(
        f"[vram] boot r{rank}: tail(only reserve)={_gib(tail)} "
        f"free_now={_gib(free_now)}; a step needing more than tail OOMs",
        flush=True,
    )


def dummy(
    *,
    tokens: int,
    is_profile: bool,
    uniform_decode: bool,
    profile_seq_lens: int | None,
    skip_attn: bool | None = None,
    context_len: int | None = None,
    note: str = "",
) -> None:
    """What the memory profile actually ran: rows, and what it deliberately
    left out of the account.

    ``skip_attn=True`` means no paging kernel ran, so no context-scaled
    attention workspace is in the measured peak; ``context_len=0`` means the
    dummy had no history at all. Both are reservations-by-omission: the real
    step pays them out of the budget's tail.
    """
    if not enabled():
        return
    if not _once(f"dummy:{tokens}:{int(is_profile)}:{int(uniform_decode)}"):
        return
    import torch

    q = 1 if uniform_decode else tokens
    alloc, res, peak = _live()
    print(
        f"[vram] dummy: rows={tokens} profile={is_profile} "
        f"uniform={uniform_decode} query_len={q} "
        f"skip_attn={'?' if skip_attn is None else skip_attn} "
        f"context_len={'?' if context_len is None else context_len} "
        f"seq_lens={'query_len (not max_model_len)' if profile_seq_lens is None else profile_seq_lens}"
        f"{(' ' + note) if note else ''} "
        f"| alloc={alloc:.2f} reserved={res:.2f} peak={peak:.2f}",
        flush=True,
    )


def gate(key: str, why: str) -> None:
    """One line per (key, why): which branch a memory-lean path took, and why.

    Needed because a path that silently never runs looks exactly like a path
    that runs and costs nothing. Keys must say what the path saves.
    """
    if not enabled():
        return
    if not _once(f"gate:{key}:{why}"):
        return
    print(f"[vram] gate {key}: {why}", flush=True)


def plan(*, rows: int, inner: int, slices: int, dummy: bool = False) -> None:
    """One line per geometry. ``dummy=True`` is the profiling forward: if the
    profile is not planned, ``act_head`` is the peak of ONE wide call rather
    than the slice walk serving does."""
    if not enabled():
        return
    if not _once(f"plan:{int(dummy)}:{rows}:{slices}"):
        return
    print(
        f"[vram] plan{' (profile)' if dummy else ''}: rows={rows} inner={inner} "
        f"slices={slices}"
        f"{' -> one wide call' if slices == 1 else ' -> slice walk'}",
        flush=True,
    )


def step(*, tokens: int, seq_max: int | None, tag: str = "") -> None:
    """A real forward. One line per distinct row count: this peak is what
    ``tail`` has to cover, and ``reserved-allocated`` says whether the loss is
    fragmentation rather than the account."""
    if not enabled():
        return
    if not _once(f"step:{tokens}"):
        return
    alloc, res, peak = _live()
    print(
        f"[vram] step: rows={tokens} seq_max={seq_max if seq_max is not None else '?'}"
        f"{(' ' + tag) if tag else ''} "
        f"| alloc={alloc:.2f} reserved={res:.2f} peak={peak:.2f} "
        f"frag={res - alloc:.2f}",
        flush=True,
    )
