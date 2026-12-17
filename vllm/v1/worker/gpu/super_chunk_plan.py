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
from typing import Any
import weakref

import torch

import numpy as np

from vllm.logger import init_logger
from vllm.v1.attention.backend import SUPER_CHUNK_REGION_ALIGN_BYTES

logger = init_logger(__name__)

__all__ = [
    "SuperChunkPlan",
    "slice_row_ranges",
    "token_axis_bands",
    "compute_token_bounds",
    "plan_from_num_scheduled_tokens",
    "band_bounds",
    "census_over_inner",
    "report_banding",
    "report_row_capacity",
    "report_row_window",
    "report_starvation",
    "sc_note",
    "sc_note_clear",
    "trace_nonfinite",
]


class SuperChunkChildren(list):
    """The child metadata list of one group, carrying its parent metadata.

    It is a plain list for every consumer that iterates slices; ``parent`` is
    the whole-batch metadata that model-side stages (the QSA compressor and
    indexer) must run against exactly once per forward, as SGLang's wrapper
    leaves them on the parent ForwardBatch.
    """

    def __init__(self, children, parent):
        super().__init__(children)
        self.parent = parent


class SuperChunkBundle(dict):
    """Layer -> metadata map of one step, carrying the parent map."""

    def __init__(self, metadata: dict, parent: dict):
        super().__init__(metadata)
        self.parent = parent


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

    def __getitem__(self, item):
        """Slices and indices work like the bounds tuple they mirror."""
        return self.bounds[item]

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
            # The per-request lengths must tile the batch: the caller builds
            # them from the same packing it hands to the model.
            raise ValueError(
                f"super-chunk packing does not add up: per-request lengths sum "
                f"to {cum}, batch has {num_tokens} tokens"
            )
        # Each sequence is cut on its OWN multiples of inner: a neighbour's
        # length must not slide the seams of the rows after it.
        start = 0
        for end in seq_cum + [num_tokens]:
            seam = start + inner
            while seam < end:
                cuts.add(seam)
                seam += inner
            start = end
    else:
        grid = inner
        while grid < num_tokens:
            cuts.add(grid)
            grid += inner

    ordered = sorted(cuts)
    if cut_align > 1 and seq_cum:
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
    # Snapping a cut down to its grid can widen the slice before it by up
    # to cut_align - 1 rows; beyond that the ratio does not fit the plan.
    limit = inner + (cut_align - 1 if cut_align > 1 else 0)
    for lo, hi in zip(ordered, ordered[1:]):
        if hi > lo:
            if hi - lo > limit:
                raise ValueError(
                    f"super-chunk slice [{lo},{hi}) is {hi - lo} tokens wide, "
                    f"limit={limit} (inner={inner}, cut_align={cut_align})"
                )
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


def mamba_slice_bounds(plan, common_attn_metadata, kv_cache_spec):
    """Token bounds for one Mamba group's slices.

    Same grid as every other component: ``plan``, i.e. windows of ``inner``
    (the native chunk-size parameter). sglang splits the two concerns the same
    way -- the loop unit is the kernel's own chunk size, while the radix
    checkpoint lives on a separate cache grid and is simply not exported when a
    window cannot host one.
    """
    # The loop unit is `inner` for every component: the checkpoint rule is
    # about exporting a state, not about how wide a kernel call may be.
    #
    # Exporting is not lost: the checkpoint builder declines per slice when
    # alignment fails; the state still threads in the request's own slot.
    return plan


def token_axis_bands(ctx: Any, total_rows: int) -> list[tuple[int, int]] | None:
    """The bands of a stage whose work is one token row at a time.

    None for a plain step. A stage that reads no batch metadata still cuts where
    the plan cuts, so a wide step never sizes a per-token temporary by the whole
    step: that is how an Engram layer's `wkv` gather reached 600 MiB and killed
    the worker on DeepSeek-V4.1-Flash / 2x3090 (measured 2026-12-10).

    Rows past the plan's end are padding, left untouched as every other walk
    leaves them; rows the plan claims beyond what the stage carries is a bug.
    """
    plan = getattr(ctx, "super_chunk_plan", None)
    if plan is None or not plan.active:
        return None
    bounds = [(int(lo), int(hi)) for lo, hi in plan]
    if not bounds or bounds[0][0] != 0 or any(hi <= lo for lo, hi in bounds):
        raise ValueError(f"the plan does not cut bands from row 0: {bounds}")
    if bounds[-1][1] > int(total_rows):
        raise ValueError(
            f"the plan cuts rows up to {bounds[-1][1]} but this stage carries "
            f"{int(total_rows)}"
        )
    return bounds


def slice_row_ranges(widths, total, bounds=None):
    """Row range of every slice, with the plan as the authority.

    A walk that only checks the *sum* of the widths can still be misaligned: if
    slice c comes up 9 rows short and a later slice 9 rows long, the total adds
    up while every slice in between writes rows it never read, and the first 9
    rows of slice c+1 keep whatever the output buffer held. That is what
    qwen38_tp2_3090 showed (2026-11-13): exactly 9 non-finite rows starting at
    row 1024, the first row of the second slice, with every module of the
    preceding layer clean.

    So the plan's bounds win, and a slice whose metadata disagrees is reported
    with its index instead of being laid out from the wrong number.
    """
    widths = [int(w) for w in widths]
    if bounds is not None:
        plan_widths = [int(hi) - int(lo) for lo, hi in bounds]
        if plan_widths != widths:
            bad = next(
                (i for i, (plan_w, got) in enumerate(zip(plan_widths, widths))
                 if plan_w != got),
                min(len(plan_widths), len(widths)),
            )
            raise ValueError(
                f"super-chunk slice {bad} carries {widths[bad]} rows but the "
                f"plan cuts it {plan_widths[bad]} wide "
                f"(plan {plan_widths}, metadata {widths})"
            )
        return [(int(lo), int(hi)) for lo, hi in bounds]
    ranges = []
    offset = 0
    for width in widths:
        ranges.append((offset, offset + width))
        offset += width
    if offset != int(total):
        raise ValueError(
            f"super-chunk slices cover {offset} rows but the batch has "
            f"{int(total)}"
        )
    return ranges


def _narrow_dcp_seq_lens(cm, per_token):
    """DCP local sequence lengths, or a loud refusal.

    On the decode side this tensor is per-row and would have to be trimmed by
    the tokens a slice has not reached yet, exactly like ``seq_lens``. That path
    is not written, and DCP is not used by the production configs, so a slice
    that meets it refuses instead of passing a full-request context length.
    """
    value = cm.dcp_local_seq_lens
    if value is None:
        return None
    if value.shape[0] == cm.num_actual_tokens:
        return per_token(value)
    raise NotImplementedError(
        "super-chunk with row-axis dcp_local_seq_lens is not implemented"
    )


def narrow_common_attn_metadata(cm, lo: int, hi: int):
    """Return the CommonAttentionMetadata view of tokens [lo, hi) of ``cm``.

    Requests are cut at their own boundaries: a slice never straddles two
    requests (the plan guarantees it), so each request contributes exactly one
    contiguous piece. ``seq_lens`` becomes ``context + query consumed up to the
    end of this piece``, which is what lets slice c+1 attend to the KV slice c
    wrote. Every per-row and per-token field is narrowed with it, so a backend
    builder sees a consistent batch and never a mix of widths.
    """
    import numpy as np
    import torch

    qsl = cm.query_start_loc_cpu.tolist()
    starts, ends = qsl[:-1], qsl[1:]
    reqs = [r for r in range(len(starts)) if ends[r] > lo and starts[r] < hi]
    # A scheduled checkpoint's offset is read off the step's query start, which a
    # slice does not share; uncut, that start is the row's own.
    step_starts = (
        cm.parent_query_starts if cm.parent_query_starts is not None else starts
    )
    checkpoints: dict[int, tuple[int, int]] | None = (
        {} if cm.mamba_prefill_checkpoints else None
    )

    new_qsl = [0]
    new_seq_lens: list[int] = []
    new_seq_upper: list[int] = []
    has_upper = cm.seq_lens_cpu_upper_bound is not None
    token_pieces: list[slice] = []
    for r in reqs:
        s, e = starts[r], ends[r]
        piece_lo = max(lo, s)
        piece_hi = min(hi, e)
        tokens = piece_hi - piece_lo
        if tokens <= 0:
            continue
        new_qsl.append(new_qsl[-1] + tokens)
        total_q = e - s
        consumed = piece_hi - s
        new_seq_lens.append(int(cm.seq_lens[r]) - (total_q - consumed))
        if has_upper:
            # The bound describes the same row as seq_lens, so it trims the
            # same way: at full length it would claim context this slice lacks.
            new_seq_upper.append(
                int(cm.seq_lens_cpu_upper_bound[r]) - (total_q - consumed)
            )
        token_pieces.append(slice(piece_lo, piece_hi))
        if checkpoints is not None and (
            ckpt := cm.mamba_prefill_checkpoints.get(r)
        ) is not None:
            # Keys are the step's rows and offsets its positions; a child that
            # stored one outside its own piece would write rows it never ran.
            position = step_starts[r] + ckpt[0]
            if piece_lo <= position < piece_hi:
                checkpoints[len(new_qsl) - 2] = (position - piece_lo, ckpt[1])

    if len(new_qsl) == 1:
        # compute_token_bounds never emits an empty slice, so reaching this
        # point means the batch packing changed between planning and build.
        raise ValueError(
            f"super-chunk slice [{lo},{hi}) covers no request row of a "
            f"{cm.num_actual_tokens}-token batch"
        )

    device = cm.query_start_loc.device
    qsl_t = torch.tensor(
        new_qsl, dtype=cm.query_start_loc_cpu.dtype,
        device=cm.query_start_loc_cpu.device,
    )
    seq_t = torch.tensor(new_seq_lens, dtype=cm.seq_lens.dtype, device=cm.seq_lens.device)
    req_idx = np.asarray(reqs, dtype=np.int64)

    def per_row(t):
        if t is None:
            return None
        return t[req_idx]

    def per_token(t):
        if t is None:
            return None
        if t.shape[0] == cm.num_actual_tokens:
            return torch.cat([t[p] for p in token_pieces])
        raise ValueError(
            f"super-chunk: field with shape {tuple(t.shape)} is neither "
            f"per-token ({cm.num_actual_tokens}) nor handled"
        )

    parent_starts = None
    if cm.parent_query_starts is not None:
        parent_starts = [cm.parent_query_starts[r] for r in reqs]
    else:
        parent_starts = [starts[r] for r in reqs]

    mm = None
    if cm.mm_req_doc_ranges is not None:
        mm = {i: cm.mm_req_doc_ranges[r] for i, r in enumerate(reqs)
              if r in cm.mm_req_doc_ranges}

    return cm.replace(
        super_chunk_slice_start=lo,
        query_start_loc=qsl_t.to(device),
        query_start_loc_cpu=qsl_t,
        seq_lens=seq_t,
        num_reqs=len(new_seq_lens),
        num_actual_tokens=new_qsl[-1],
        max_query_len=max(
            new_qsl[i + 1] - new_qsl[i] for i in range(len(new_seq_lens))
        ),
        max_seq_len=max(new_seq_lens),
        block_table_tensor=per_row(cm.block_table_tensor),
        slot_mapping=per_token(cm.slot_mapping),
        positions=per_token(cm.positions),
        is_prefilling=per_row(cm.is_prefilling),
        seq_lens_cpu_upper_bound=(
            torch.tensor(
                new_seq_upper,
                dtype=cm.seq_lens_cpu_upper_bound.dtype,
                device=cm.seq_lens_cpu_upper_bound.device,
            )
            if has_upper
            else None
        ),
        dcp_local_seq_lens=_narrow_dcp_seq_lens(cm, per_token),
        dcp_local_seq_lens_cpu_upper_bound=per_row(
            cm.dcp_local_seq_lens_cpu_upper_bound
        ),
        req_idx=req_idx,
        parent_query_starts=parent_starts,
        causal=(
            per_row(cm.causal) if isinstance(cm.causal, torch.Tensor) else cm.causal
        ),
        rswa_prefix_lens=per_row(cm.rswa_prefix_lens),
        encoder_seq_lens=per_row(cm.encoder_seq_lens),
        encoder_seq_lens_cpu=(
            None if cm.encoder_seq_lens_cpu is None else cm.encoder_seq_lens_cpu[req_idx]
        ),
        mamba_prefill_checkpoints=checkpoints or None,
        mm_req_doc_ranges=mm,
        logits_indices_padded=None,
        num_logits_indices=None,
        max_logits_per_req=None,
        _num_computed_tokens_cache=None,
        _token_to_req_indices_cache=None,
    )


def slice_count_of(attn_metadata, layer_name) -> int | None:
    """How many slices this layer's metadata carries, or None for a plain step.

    Two shapes reach a layer: a plain batch (one metadata per layer) and a
    super-chunk step (a list per layer). A **profile run** has no batch at all --
    `attn_metadata` is None while the KV cache is being sized -- and asking it
    for a plan is how GLM-5.3's boot died with "'NoneType' object has no
    attribute 'get'" (2026-11-13, mla.py:189). Every caller that wants to walk
    slices goes through here instead of touching the dict itself.
    """
    if not isinstance(attn_metadata, dict):
        return None
    own = attn_metadata.get(layer_name)
    if not isinstance(own, list):
        return None
    return len(own)


def slice_attn_metadata(ctx, index: int):
    """This step's metadata narrowed to one plan slice.

    The runner-level walk below runs the whole model per slice, which is how the
    reference (SGLang) keeps every kernel inside its own chunk: components do not
    each need their own slicing path, and no buffer is ever handed a row range
    wider than the engine's inner width. The per-slice narrowing already exists
    for the components that do slice themselves -- it is the same view.
    """
    from vllm.forward_context import slice_forward_context

    attn_metadata = ctx.attn_metadata
    if not isinstance(attn_metadata, dict):
        return attn_metadata
    names = [
        name
        for name, value in attn_metadata.items()
        if isinstance(value, list) and len(value) > index
    ]
    if not names:
        return attn_metadata
    return slice_forward_context(ctx, index, names).attn_metadata


#: Where each model input keeps its tokens, declared by rank wherever this file
#: knows the layout: the staged rope keeps positions as [num_dims, num_tokens].
_DECLARED_TOKEN_AXIS = {"positions": {2: -1}}


def _token_axis_of(shape) -> int:
    """The convention alone, with nothing to check it against: a leading
    length-1 axis is the batch, so tokens sit on dim 1, else dim 0.

    This is the rule; `_token_axis` is the rule checked against a forward. A
    census that asked ``shape[0]`` instead would read a pre-packed table's batch
    axis as its rows and never see the tokens it carries.
    """
    return 1 if (len(shape) > 1 and shape[0] == 1) else 0


def _token_axis(value: torch.Tensor, key: str, total: int) -> int:
    """The axis ``value`` keeps its tokens on, checked against a row count.

    A caller that knows how many rows it handed over should not guess: an axis
    holding exactly ``total`` entries is the answer, and one match decides. With
    nothing matching -- or two axes the same length, which says nothing -- the
    convention in `_token_axis_of` decides and the assertion below reports a
    layout this file does not know.
    """
    declared = _DECLARED_TOKEN_AXIS.get(key, {}).get(value.ndim)
    if declared is not None:
        axis = declared
    else:
        matches = [a for a in range(value.dim()) if int(value.shape[a]) == int(total)]
        axis = matches[0] if len(matches) == 1 else _token_axis_of(value.shape)
    assert value.shape[axis] == total, (
        f"super-chunk: {key} has {value.shape[axis]} rows on token axis {axis} "
        f"of {tuple(value.shape)}; this forward carries {total} tokens"
    )
    return axis


#: Triton specializes on 64-byte-aligned pointers, and a band starts where the
#: batch packing puts it, not where a kernel's element size wants it.

#: A copy made here has to outlive the launch, not the call: these models read it
#: from an aux stream, so a block freed at the call is reused while still in use.
_BAND_SLICE_KEEPALIVE: list[torch.Tensor] = []


def begin_band_step() -> None:
    """Forget the previous step's band copies. Called once per step."""
    _BAND_SLICE_KEEPALIVE.clear()


def aligned_token_slice(value: torch.Tensor, axis: int, lo: int, length: int):
    """``value`` cut at [lo, lo+length) on ``axis``, safe for a compiled kernel.

    The plan may cut on a request's own grid, so the absolute row -- and so the
    byte offset -- is anything; copying an unaligned cut keeps the values and
    returns a pointer the kernel accepts. An aligned cut stays a view.
    """
    part = value.narrow(axis, lo, length)
    if part.data_ptr() % SUPER_CHUNK_REGION_ALIGN_BYTES == 0:
        return part
    # A leading-axis cut stays contiguous while drifting off the boundary, so ask
    # for the copy directly; a strided cut gets it from `contiguous`.
    part = part.clone() if part.is_contiguous() else part.contiguous()
    _BAND_SLICE_KEEPALIVE.append(part)
    return part


def slice_model_inputs(model_inputs: dict, lo: int, hi: int, total: int):
    """The token-axis inputs of one slice.

    Each per-token input is cut on the axis `_token_axis` names for it, so no
    shape is ever resolved by which branch happens to match first. Everything
    else in the dict (encoder outputs, weights, caches) is one object shared by
    every slice. ``total`` is the padded width, so a slice that runs past the
    real tokens is not requested.
    """
    out = dict(model_inputs)
    hi = min(hi, total)
    for key in ("input_ids", "positions", "inputs_embeds"):
        value = out.get(key)
        if isinstance(value, torch.Tensor):
            out[key] = aligned_token_slice(
                value, _token_axis(value, key, total), lo, hi - lo
            )
    return out


def write_step_rows(dst: torch.Tensor, part: torch.Tensor, lo: int) -> None:
    """Put ``part``'s rows into ``dst`` at offset ``lo``.

    The write-side counterpart of `aligned_token_slice`, so which band lands
    where has one home instead of one expression per caller. The destination's
    axis needs no check: it is the axis holding `step_rows`, and a step with more
    than one band has more than one row, so the convention cannot mistake it for
    a batch of one. An overrun is a wrong answer, not a shorter one, so it raises
    rather than clipping.
    """
    axis = _token_axis_of(dst.shape)
    rows = int(part.shape[axis])
    assert lo + rows <= int(dst.shape[axis]), (
        f"super-chunk: {tuple(part.shape)} at offset {lo} overruns "
        f"{tuple(dst.shape)} on token axis {axis}"
    )
    dst.narrow(axis, lo, rows).copy_(part)


def step_output_like(part, part_rows: int, step_rows: int):
    """A destination shaped like ``part`` but holding ``step_rows`` rows.

    The step's output is allocated once, from the first band, and every later
    band writes into it: joining the bands to concatenate them leaves the step's
    rows resident twice, which is the piece a long step has no room for. The axis
    comes from `_token_axis` checked against the band's rows, because a one-row
    band is a band, not a batch of one, and a guess cannot tell them apart.
    """
    if isinstance(part, torch.Tensor):
        shape = list(part.shape)
        shape[_token_axis(part, "model_output", part_rows)] = step_rows
        return torch.empty(
            shape, dtype=part.dtype, device=part.device, requires_grad=part.requires_grad
        )
    if part is None:
        return None
    if isinstance(part, tuple):
        return tuple(step_output_like(p, part_rows, step_rows) for p in part)
    if isinstance(part, list):
        return [step_output_like(p, part_rows, step_rows) for p in part]
    raise TypeError(f"cannot hold a model output of type {type(part).__name__}")


def write_step_output(dst, part, lo: int):
    """Write one band into the step's output; the structural case recurses."""
    if isinstance(part, torch.Tensor):
        write_step_rows(dst, part, lo)
        return dst
    if part is None:
        return None
    if isinstance(part, (tuple, list)):
        for destination, piece in zip(dst, part):
            write_step_output(destination, piece, lo)
        return dst
    raise TypeError(f"cannot hold a model output of type {type(part).__name__}")


def concat_slices(parts):
    """Join whole model outputs that are all already in hand.

    A model with aux hidden states returns a tuple whose elements are per-layer
    sequences, so the join is structural; a plain `torch.cat` on it fails. The
    tensor branch keeps its rows on dim 0, which is what a model output is; a
    step walking its bands does not call this at all -- it writes each band into
    `step_output_like`, whose axis is checked against the band's rows, and drops
    the band, because holding every band to join them at the end costs the step's
    rows twice.
    """
    if len(parts) == 1:
        return parts[0]
    first = parts[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(list(parts), dim=0)
    if first is None:
        return None
    if isinstance(first, tuple):
        return tuple(concat_slices([p[i] for p in parts]) for i in range(len(first)))
    if isinstance(first, list):
        return [concat_slices([p[i] for p in parts]) for i in range(len(first))]
    raise TypeError(f"cannot join a model output of type {type(first).__name__}")


_BAND_REPORTED: set[tuple[str, str]] = set()
_BAND_WIDEST: dict[str, int] = {}
_CENSUS_REPORTED: set[tuple] = set()
_BIGS_REPORTED: set[tuple] = set()
_CAPACITY_REPORTED: set[tuple[str, int]] = set()
_WINDOW_REPORTED: set[tuple[str, tuple[int, int]]] = set()
_STARVATION_REPORTED: set[tuple[int, tuple]] = set()
SC_NOTES: dict[str, int] = {}
_NONFINITE_REPORTED: set[tuple[str, str]] = set()


def trace_nonfinite(values, site: str, stage: str) -> int:
    """Report the first stage whose own output holds a non-finite value.

    One line per stage, because the layer that made the value is the one asked
    about and every later layer only carries it. Returns the count, so a caller
    can assert the probe works without reading the log.
    """
    from vllm.utils.lk_moe_env import super_chunk_trace_enabled

    if values is None or not super_chunk_trace_enabled():
        return 0
    if values.is_cuda and torch.cuda.is_current_stream_capturing():
        # Counting needs a sync, and a capture may not hold one: the captured
        # step is a dummy forward, so nothing is lost by skipping it.
        return 0
    bad = ~torch.isfinite(values)
    count = int(bad.sum())
    key = (site, stage)
    if not count or key in _NONFINITE_REPORTED:
        return count
    _NONFINITE_REPORTED.add(key)
    flat = bad.flatten(1) if bad.dim() > 1 else bad.reshape(1, -1)
    logger.info(
        "[sc-trace] first non-finite at %s %s shape=%s count=%d first_row=%d",
        site, stage, tuple(int(d) for d in values.shape), count,
        int(flat.any(dim=1).to(torch.int8).argmax()))
    return count


def band_bounds(plan, rows: int, site: str) -> list[tuple[int, int]] | None:
    """The bands ``site`` must loop over, or None for a monolithic run.

    None is a verdict, not an absence: a stage that quietly keeps its whole-step
    shape is how a block wider than ``inner`` survives a super-chunk step, and
    that is the one failure mode the plan cannot fix by itself.
    """
    from vllm.utils.lk_moe_env import super_chunk_loops_disabled

    bounds = [(int(lo), int(hi)) for lo, hi in (plan.bounds if plan else ())]
    if len(bounds) > 1 and bounds[-1][1] == int(rows):
        if super_chunk_loops_disabled(site):
            reason = "loop off"
        else:
            _report_band(site, f"BAND bands={len(bounds)}", rows)
            return bounds
    if not bounds:
        reason = "no plan"
    elif len(bounds) == 1:
        reason = "single band"
    elif bounds[-1][1] != int(rows):
        reason = f"plan ends at {bounds[-1][1]} rows, forward has {rows}"
    _report_band(site, f"FALLBACK {reason}", rows)
    return None


def stream_tensors(value) -> tuple:
    """The tensors a handed-over stream names.

    A layer hands its in/out streams over as a tensor or, while the MoE reduction
    is still open, as the value carrying its parts. The census has to see one set
    of tensors either way, or an open reduction is filed as a stage that skipped
    its loop.
    """
    from vllm.model_executor.layers.fused_moe.moe_output import (
        MoEOutput,
        UnfinalizedMoEOutput,
    )

    if value is None:
        return ()
    if isinstance(value, torch.Tensor):
        return (value,)
    if isinstance(value, MoEOutput):
        return stream_tensors(value.routed) + stream_tensors(value.shared_output)
    if isinstance(value, UnfinalizedMoEOutput):
        return (value.gemm2_permuted,)
    raise AssertionError(f"{type(value).__name__} is not a stream the census knows")


def _instance_dict(obj) -> dict | None:
    try:
        return vars(obj)
    except TypeError:
        return {}


def _block_holders(obj, skip=(), depth: int = 1) -> str:
    """Name what keeps a wide block alive, as far as the heap can say it.

    A frame's locals are never read here: reading them returns a dict the frame
    keeps, and the block then outlives the forward that named it, so the census
    would hold the rows it is counting. What only a running frame holds is
    therefore ``unheld``, and a stream the model handed over is named by its own
    declaration. ``skip`` names the census's own scans.
    """
    import gc

    skip_ids = {id(item) for item in skip}
    names: set[str] = set()
    for ref in gc.get_referrers(obj):
        if id(ref) in skip_ids:
            continue
        if isinstance(ref, dict):
            names.update(f"dict[{k}]" for k, v in ref.items() if v is obj)
        elif isinstance(ref, (list, tuple)):
            if depth:
                # A bare index in an anonymous container identifies nothing, so a
                # container only counts as a holder once its own holder has a name.
                owner = _block_holders(ref, skip, depth - 1)
                names.update(
                    f"{owner}.{type(ref).__name__}[{index}]"
                    for index, value in enumerate(ref)
                    if value is obj
                    and owner != "unheld"
                    and not owner.startswith("dict[")
                )
        else:
            members = _instance_dict(ref) or {}
            names.update(
                f"{type(ref).__name__}.{k}" for k, v in members.items() if v is obj
            )
    # An owner-qualified name is the answer, so it sorts before a bare index.
    ordered = sorted(names, key=lambda name: ("." not in name, name))
    return "|".join(ordered[:4]) or "unheld"


_STEP_STREAMS: tuple = ()
_STEP_STREAM_HELD: tuple = ()
_STEP_STREAM_COSTS: dict = {}


def declare_step_stream_bytes(name: str, cost) -> None:
    """Add a whole-step stream a component allocates inside itself.

    `declare_step_streams` can only name what the loop is holding, and a buffer a
    layer allocates and frees within its own call is never in that argument list,
    so this is the only place the promise can learn its cost. One entry per NAME:
    the streams belong to a step, not to a layer, and one step runs the component
    once per layer. The name is the owner-qualified one the census prints.
    """
    rows = _step_rows_for_promise()
    priced = cost(rows)
    if rows and priced <= 0:
        raise ValueError(
            f"BUG: step stream {name!r} prices to nothing at the {rows} rows a step "
            "can have; a stream that costs nothing has no business in the promise."
        )
    held = _STEP_STREAM_COSTS.get(name)
    # A draft model's geometry may register after the target's: the promise is
    # the widest thing any registration saw, so a narrower one cannot delete it.
    if held is None or priced >= held(rows):
        _STEP_STREAM_COSTS[name] = cost


def declare_step_streams(*values) -> None:
    """Say which streams THIS step may hold at its full width: the one place that says it.

    The census can only excuse what it is told, and a layer cannot name what it
    was never handed, so the model that owns the loop states its own streams. A
    declaration replaces the last one because it describes one step: excusing a
    stream that outlived its step is how a leak stops being visible. The
    references are weak because a census entry must not keep a step's rows alive.

    The cost per row is read HERE, while the tensor is alive, and the promise is
    made from that record: reading it later would let the collector decide what
    a step may need. Costs named by :func:`declare_step_stream_bytes` are left
    alone here -- they state geometry, not what one step happened to hold.
    """
    global _STEP_STREAMS, _STEP_STREAM_HELD
    refs: list = []
    costs: list = []
    seen: set[int] = set()
    for value in values:
        for stream in stream_tensors(value):
            storage = stream.untyped_storage().data_ptr()
            if storage in seen:
                continue
            seen.add(storage)
            refs.append(weakref.ref(stream))
            costs.append(
                (
                    _stream_bytes_per_row(stream),
                    "x".join(str(int(d)) for d in stream.shape)
                    + f" {stream.dtype}",
                )
            )
    _STEP_STREAMS = tuple(refs)
    _STEP_STREAM_HELD = tuple(costs)


def _stream_bytes_per_row(stream) -> int:
    """What one token row of this stream costs, or 0 if it has no rows of its own.

    Only a tensor that owns the storage it names has a cost per row: a view into
    a wider buffer does not grow when its rows grow, and stating a second
    derivation for it is how a budget gets a number nothing allocates.
    """
    storage = stream.untyped_storage()
    if storage.nbytes() != stream.numel() * stream.element_size():
        return 0
    rows = int(stream.shape[_token_axis_of(tuple(int(d) for d in stream.shape))])
    return storage.nbytes() // rows if rows > 0 else 0


def step_stream_tensors() -> tuple:
    """The declared streams still alive: a step that ended excuses nothing."""
    return tuple(ref() for ref in _STEP_STREAMS if ref() is not None)


def _step_rows_for_promise() -> int:
    """The rows a step can have, read from the same leaf the scheduler reads."""
    from vllm.utils.lk_moe_env import get_super_chunk_size

    return int(get_super_chunk_size())


def step_stream_terms() -> tuple[tuple[str, int], ...]:
    """The whole-step streams as named bytes, the one list the promise is made of.

    A report that recomputed the total would be a second derivation of it, so
    the total below is this list summed and nothing else adds to it. A zero in
    the list always names its reason: a view owns no storage, and an engine
    without a super-chunk has no step width to price at all.
    """
    step_rows = _step_rows_for_promise()
    no_axis = "" if step_rows else " no-step"
    held = [
        (f"held:{label}{' view' if not cost else no_axis}", cost * step_rows)
        for cost, label in _STEP_STREAM_HELD
    ]
    named = [
        (f"{name}{no_axis}", fn(step_rows)) for name, fn in _STEP_STREAM_COSTS.items()
    ]
    return tuple(held) + tuple(named)


def step_stream_peak_bytes() -> int:
    """What the declared streams cost at the rows a step can have, in bytes.

    A stream is declared at whatever width the forward that declared it ran at,
    and the profile forward runs one band, so the profile peak never shows them:
    the KV budget was made from a step that held fewer rows than the scheduler is
    allowed to admit. The cost of a step is therefore a stream's bytes per token
    row times the rows a step can have, and the rows come from the same leaf the
    scheduler reads.

    Every declared stream is counted, alive or not: this is the promise the KV
    budget is made from, and a promise that vanished with the tensors that
    carried it would size the pool by the collector's timing. Whether a stream is
    held right now is a different question, and the census asks it of the
    references.
    """
    return sum(value for _, value in step_stream_terms())


def _block_bytes(shape, dtype_name: str) -> int:
    """What a block of this shape and dtype costs, from the shape alone.

    Rows cannot rank two blocks: the same 1024 rows cost 10 MiB at one stride and
    1 GiB at another, and a step's room is written in bytes, not rows.
    """
    dims = [int(dim) for dim in shape]
    elements = 1
    for dim in dims:
        elements *= dim
    return elements * getattr(torch, dtype_name.rsplit(".", 1)[-1]).itemsize


_PROMISED_PEAK_BYTES: list[int] = []


def set_promised_peak_bytes(value: int) -> None:
    """Record the byte line the KV budget was made with, once per worker process.

    The worker that sized the headroom owns the number. A forward cannot ask for
    it: no VllmConfig context is set while a step runs, so a census that asked
    would end the step it came to explain.
    """
    _PROMISED_PEAK_BYTES[:] = [int(value)]


def _promised_peak_bytes() -> int | None:
    """The byte line a step is allowed to need, or None if none was recorded.

    ``vram_contract.headroom_bytes`` and this read the same value the worker set,
    so the census and the pool never quote two promises for one engine.
    """
    return _PROMISED_PEAK_BYTES[0] if _PROMISED_PEAK_BYTES else None


def census_over_inner(inner: int, promise_bytes: int, cover=()) -> tuple[dict, dict, dict]:
    """What is live that the plan did not ask for: by rows, and by bytes.

    Two questions, one scan, two verdicts that never borrow each other's count.
    ``groups`` files the blocks carrying more than ``inner`` rows -- the banding
    question -- and rows are counted on the token axis, not on dim 0, because a
    table that packs its batch in front of its tokens is wide in exactly the way
    the invariant is about. ``bigs`` files the blocks costing more than
    ``promise_bytes`` -- the budget question, which a row test cannot see: a
    chunk-state table holds rows/64 entries of a geometric size and OOMs a step
    whose every row count is legal. ``promise_bytes`` is None where this process
    never recorded the promise the KV budget was made with, and then no byte
    verdict is made -- an unquoted promise must not read as a step that fits.

    Nothing is allocated here on purpose, and the scan is excluded from the
    holders: a census that reports its own walk as a per-layer leak measures
    nothing but itself.

    A block is filed as ``own`` or ``shared`` against the covered streams by
    *storage*, not by address: a band's slice of the layer's whole-step stream
    starts at its own pointer while naming the same bytes, and reading that as a
    fresh wide allocation is how a correct stage gets accused of skipping a loop.
    """
    import gc

    live = [t for item in cover for t in stream_tensors(item)]
    live += step_stream_tensors()
    cover_ptrs = {t.data_ptr() for t in live}
    cover_storages = {t.untyped_storage().data_ptr() for t in live}
    groups: dict[tuple, int] = {}
    holders: dict[tuple, list[str]] = {}
    bigs: dict[tuple, int] = {}
    # Naming a holder costs a heap walk of its own, so only the blocks a report
    # can show get named; every block is still counted.
    to_label = 6
    scanned = gc.get_objects()
    for obj in scanned:
        if not isinstance(obj, torch.Tensor) or not obj.is_cuda or obj.dim() < 2:
            continue
        if obj.dtype not in (torch.bfloat16, torch.float16):
            continue
        if obj.data_ptr() in cover_ptrs:
            continue
        shape = tuple(int(d) for d in obj.shape)
        key = (shape, str(obj.dtype), "shared" if (
            obj.untyped_storage().data_ptr() in cover_storages
        ) else "own")
        if int(shape[_token_axis_of(shape)]) > int(inner):
            groups[key] = groups.get(key, 0) + 1
            if key[2] == "own" and to_label > 0:
                to_label -= 1
                named = holders.setdefault(key, [])
                label = _block_holders(obj, (scanned,))
                if label not in named:
                    named.append(label)
        if key[2] == "own" and promise_bytes and _block_bytes(shape, key[1]) > (
            promise_bytes
        ):
            bigs[key] = bigs.get(key, 0) + 1
    return groups, holders, bigs


def report_site_width(site: str, rows: int, inner: int, rounds: int) -> None:
    """Say at one site whether the step's rows arrived or stopped at a slice.

    A component that walks the step in rounds is not banded by the plan, so the
    banding verdict of the layer does not describe it; and a component that is not
    walked at all has a width too. Either way the boot-time footprint was not
    measured with a step wider than any seen before, which is why this is said at
    a record width and not once per process.
    """
    if inner > 0:
        _report_band(
            site,
            f"ROUNDS rounds={int(rounds)} inner={int(inner)}"
            if rounds > 1
            else f"ONE PASS inner={int(inner)}",
            rows,
        )


def report_row_capacity(name: str, capacity: int, high: int, site: str = "") -> None:
    """Report once that a per-token buffer was asked to hold more rows than it has.

    A super-chunk step is wider than one band, so a buffer sized by the band
    width is written past its end by the band that starts beyond it -- and the
    failure surfaces as a later layer's non-finite output, not here.
    """
    from vllm.utils.lk_moe_env import super_chunk_census_enabled

    if not super_chunk_census_enabled() or int(high) <= int(capacity):
        return
    key = (name, int(capacity))
    if key in _CAPACITY_REPORTED:
        return
    _CAPACITY_REPORTED.add(key)
    logger.info(
        "[sc-cap] %s holds %d rows, %d addressed at %s",
        name, int(capacity), int(high), site or "-")


def report_row_window(name: str, lo: int, hi: int, site: str = "") -> None:
    """Report once the row window a stage addresses, so writer and reader can be
    compared: a shared per-token buffer addressed by step-wide rows in one stage
    and by slice-local rows in another reads valid memory at the wrong offset.
    """
    from vllm.utils.lk_moe_env import super_chunk_census_enabled

    if not super_chunk_census_enabled():
        return
    key = (name, (int(lo), int(hi)))
    if key in _WINDOW_REPORTED:
        return
    _WINDOW_REPORTED.add(key)
    logger.info(
        "[sc-win] %s rows [%d,%d) at %s", name, int(lo), int(hi), site or "-")


def sc_note(**fields: int) -> None:
    """Remember the scheduler's own intermediate values for the starvation
    line: the walk is branched, so the values are captured where they are set.
    """
    from vllm.utils.lk_moe_env import super_chunk_census_enabled

    if super_chunk_census_enabled():
        SC_NOTES.update(fields)


def sc_note_clear() -> None:
    """Start a schedule pass with no stale values, so the starvation line can
    only ever report the pass that just ran."""
    SC_NOTES.clear()


def report_starvation(scheduler) -> None:
    """Report once per queue signature that requests wait while a step ran no
    model: the scheduler sleeps and asks again with nothing advanced, so the
    first thing to learn is which queue is holding the work.
    """
    from vllm.utils.lk_moe_env import super_chunk_census_enabled

    if not super_chunk_census_enabled():
        return
    queues = {
        "waiting": len(scheduler.waiting),
        "kv_holding": len(scheduler.kv_holding_waiting),
        "async_kv": len(scheduler.async_kv_waiting),
        "deferred": len(scheduler.deferred_waiting),
    }
    head = ""
    if queues["waiting"]:
        req = scheduler.waiting.peek_request()
        # The arithmetic that decides whether this request can be admitted at
        # all, so a skipped head is readable without another step.
        # The rows the scheduler would want for this request, recomputed with
        # its own arithmetic: 0 here means admission arithmetic, not capacity.
        rows = min(
            int(scheduler.max_model_len) - int(req.num_computed_tokens)
            - int(scheduler.num_sampled_tokens_per_step),
            int(req.num_tokens) - int(req.num_computed_tokens),
        )
        head = (
            f" head=prompt {int(req.num_prompt_tokens)}/tokens {int(req.num_tokens)}"
            f" computed {int(req.num_computed_tokens)} want {rows}"
            f" max_len {int(scheduler.max_model_len)}"
            f" sampled {int(scheduler.num_sampled_tokens_per_step)}"
            f" status {req.status.name}"
        )
    notes = " ".join(f"{k}={v}" for k, v in sorted(SC_NOTES.items()))
    pool = scheduler.kv_cache_manager.block_pool
    notes += (
        f" step={int(scheduler.sched_step_seq)}"
        f" kv_stopped={int(scheduler.prefill_kv_stopped)}"
        f" free={int(pool.get_num_free_blocks())}/{int(pool.num_gpu_blocks)}"
        f" watermark={int(scheduler.kv_cache_manager.watermark_blocks)}"
    )
    run_note = ""
    if scheduler.running:
        run = scheduler.running[0]
        in_flight = int(run.num_in_flight_tokens)
        run_note = (
            f" run=prompt {int(run.num_prompt_tokens)}/computed"
            f" {int(run.num_computed_tokens)} in_flight {in_flight}"
            f" stale {int(run.num_stale_output_tokens)}"
            f" free_basis {max(0, int(run.num_computed_tokens) - in_flight)}"
            f" preempts {int(run.num_preemptions)}"
        )
    notes += run_note
    signature = (int(len(scheduler.running)), tuple(sorted(queues.items())), head,
                 notes)
    if signature in _STARVATION_REPORTED:
        return
    _STARVATION_REPORTED.add(signature)
    if scheduler.running:
        # The recycling boundary is `computed - in_flight`, and a request can
        # hold the whole pool while the waiting side stays empty.
        held = sum(
            1
            for group in scheduler.kv_cache_manager.coordinator.get_blocks(
                scheduler.running[0].request_id
            )
            for block in group
            if not block.is_null
        )
        notes += f" held {held}"
    logger.info(
        "[sc-starve] running=%d %s budget=%d active=%d streaming=%d %s%s",
        len(scheduler.running),
        " ".join(f"{name}={count}" for name, count in queues.items()),
        scheduler.max_num_scheduled_tokens,
        scheduler.max_num_active_reqs,
        scheduler.num_waiting_for_streaming_input,
        notes,
        head,
    )


def report_banding(rows: int, site: str, cover=()) -> None:
    """Say how this stage is banded, and what stayed wider than ``inner``.

    Deduplicated per layer and table: the layer a wide block first appears at is
    the answer here, so a single global line would hide it.
    """
    from vllm.forward_context import get_forward_context
    from vllm.utils.lk_moe_env import super_chunk_census_enabled

    plan = getattr(get_forward_context(), "super_chunk_plan", None)
    bounds = band_bounds(plan, rows, site)
    if not super_chunk_census_enabled() or plan is None:
        return
    if int(rows) <= int(plan.inner):
        return
    promise = _promised_peak_bytes()
    groups, holders, bigs = census_over_inner(plan.inner, promise, cover)
    wide_key = (site, tuple(sorted((str(k), v) for k, v in groups.items())))
    if wide_key not in _CENSUS_REPORTED:
        _CENSUS_REPORTED.add(wide_key)
        own: dict[tuple, int] = {}
        shared = 0
        for (shape, dt, kind), n in groups.items():
            if kind == "own":
                own[(shape, dt)] = own.get((shape, dt), 0) + n
            else:
                shared += n
        ordered = sorted(own.items(), key=lambda kv: -kv[1])[:6]
        table = " ".join(
            f"{list(shape)}x{n}={_block_bytes(shape, dt) >> 20}MiB"
            f"+{dt.rsplit('.', 1)[-1]}"
            f"<{'|'.join(holders.get((shape, dt, 'own'), ('unnamed',))[:2])}>"
            for (shape, dt), n in ordered
        )
        logger.info(
            "[sc-census] first seen at %s rows=%d inner=%d banded=%s own=%d "
            "same-storage=%d declared=%d promise=%s extras=%dMiB%s",
            site,
            rows,
            plan.inner,
            bounds is not None,
            sum(own.values()),
            shared,
            len(step_stream_tensors()),
            "none" if promise is None else f"{promise >> 20}MiB",
            sum(n * _block_bytes(shape, dt) for (shape, dt), n in own.items()) >> 20,
            " | " + table if table else "",
        )
    big_key = (site, tuple(sorted((str(k), v) for k, v in bigs.items())))
    if bigs and big_key not in _BIGS_REPORTED:
        _BIGS_REPORTED.add(big_key)
        # A row count cannot rank two blocks, so this is the other half of the
        # verdict: what is live costs more than the step was promised room for.
        logger.warning(
            "[sc-census] %s holds %s, over the %dMiB this engine promised a step"
            " -- the rows are legal, the bytes are not",
            site,
            " ".join(
                f"{list(shape)}x{n}={_block_bytes(shape, dt) >> 20}MiB"
                f"+{dt.rsplit('.', 1)[-1]}"
                for (shape, dt, _kind), n in sorted(
                    bigs.items(),
                    key=lambda kv: -kv[1] * _block_bytes(kv[0][0], kv[0][1]),
                )[:4]
            ),
            promise >> 20,
        )


def _report_band(site: str, verdict: str, rows: int = 0) -> None:
    """Say how one stage is banded, behind the census switch.

    A once-per-site line is used up by the first warmup shape, after which the
    step that needed proving and the step that skipped banding are both silent.
    So a verdict is said once, and an already-said verdict is said again when the
    step is wider than any this site has spoken about: that is the step whose
    footprint nothing was measured with.
    """
    from vllm.utils.lk_moe_env import super_chunk_census_enabled

    if not super_chunk_census_enabled():
        return
    key = (site, verdict)
    if key in _BAND_REPORTED and int(rows) <= _BAND_WIDEST.get(site, 0):
        return
    _BAND_REPORTED.add(key)
    _BAND_WIDEST[site] = max(_BAND_WIDEST.get(site, 0), int(rows))
    logger.info("[sc-band] site=%s rows=%d %s", site, rows, verdict)
