"""Super-chunk token plan (SGLang parity, vLLM side).

One prefill step may carry a super-chunk of up to ``LK_GPU_PREFILL_SUB_M``
tokens (the scheduler raises its per-forward cap to SUB_M). Every component
except the lk_moe MoE has to walk that forward in ``inner``-sized slices, where
``inner`` is the scheduler's ``--max-num-batched-tokens`` — a parameter, never a
literal — and lk_moe alone consumes the whole SUB_M batch.

This module owns the cut arithmetic. It is a straight port of
``sglang/python/sglang/srt/layers/attention/super_chunk_backend.py::
compute_super_chunk_token_bounds`` with the same two invariants:

  * cuts land on the inner grid AND on every sequence boundary, so no slice
    straddles two requests (that shape traps the attention kernels);
  * a slice that starts mid-sequence is snapped down to a multiple of the
    backend's compression ratio measured from its own sequence start (QSA
    compresses ``ratio`` tokens into one index entry; a misaligned prefix
    means half a group is written).

Both numbers come from configuration: ``inner`` from
``scheduler_config.max_num_batched_tokens``, the ratio from the attention
backend that consumes the plan.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "SuperChunkPlan",
    "compute_token_bounds",
    "plan_from_num_scheduled_tokens",
]


@dataclass(frozen=True)
class SuperChunkPlan:
    """Token-axis slices of one forward, each at most ``inner`` rows."""

    inner: int
    num_tokens: int
    bounds: tuple[tuple[int, int], ...]

    @property
    def active(self) -> bool:
        return len(self.bounds) > 1

    def __iter__(self):
        return iter(self.bounds)

    def __len__(self) -> int:
        return len(self.bounds)


def compute_token_bounds(
    num_tokens: int,
    inner: int,
    seq_lens: np.ndarray | list[int] | None = None,
    cut_align: int = 1,
) -> tuple[tuple[int, int], ...]:
    """Return ``[(lo, hi), ...]`` covering ``[0, num_tokens)``.

    ``seq_lens`` is the per-request query length (not the context length); pass
    ``None`` when the caller cannot know the packing, in which case cuts stay on
    the plain inner grid.
    """
    if num_tokens <= 0:
        return ()
    if inner <= 0:
        return ((0, num_tokens),)

    cuts: set[int] = {0, num_tokens}
    grid = inner
    while grid < num_tokens:
        cuts.add(grid)
        grid += inner

    seq_cum: list[int] = []
    if seq_lens is not None and len(seq_lens) > 0:
        cum = 0
        for length in seq_lens:
            length = int(length)
            if length <= 0:
                continue
            cum += length
            if cum >= num_tokens:
                break
            cuts.add(cum)
            seq_cum.append(cum)
        if cum != num_tokens:
            # The packing does not add up (padding, or a caller that only knows
            # part of it): keep the grid-only plan, the gate in the caller is
            # responsible for disabling the wrapper in that case.
            seq_cum = []

    ordered = sorted(cuts)
    if cut_align > 1 and seq_cum:
        starts = [0] + seq_cum[:-1] if len(seq_cum) > 1 else [0]
        snapped = sorted(cuts)
        for i, cut in enumerate(ordered):
            if cut <= 0 or cut >= num_tokens:
                continue
            # Sequence that owns this cut: last boundary strictly below it.
            owner_start = 0
            for boundary in seq_cum:
                if boundary <= cut:
                    owner_start = boundary
                else:
                    break
            offset = cut - owner_start
            if offset % cut_align:
                cut = owner_start + offset - (offset % cut_align)
            if cut <= 0:
                continue
            snapped[i] = cut
        ordered = sorted(set(snapped))

    bounds: list[tuple[int, int]] = []
    for lo, hi in zip(ordered, ordered[1:]):
        if hi > lo:
            bounds.append((lo, hi))
    return tuple(bounds)


def plan_from_num_scheduled_tokens(
    num_scheduled_tokens: np.ndarray | list[int],
    inner: int,
    cut_align: int = 1,
) -> SuperChunkPlan:
    num_tokens = int(sum(int(x) for x in num_scheduled_tokens))
    bounds = compute_token_bounds(num_tokens, inner, num_scheduled_tokens, cut_align)
    return SuperChunkPlan(inner=inner, num_tokens=num_tokens, bounds=bounds)
