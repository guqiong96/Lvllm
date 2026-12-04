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
    from vllm.utils.lk_moe_env import is_vram_ledger_enabled

    return is_vram_ledger_enabled()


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


def ownership(*, model: object, speculator: object, weights: int, rank: int) -> None:
    """Reachable vs live: is the residual the model tree's, or nobody's?

    ``weights`` (model_memory_usage) is a free-memory delta taken while the
    model is loaded; the profile residual is a torch-allocation delta - both end
    up in ``total_consumed``, so they can double count and they can each miss.
    Summing what the module tree actually holds, by allocator storage, is the
    third opinion that says which.

    Traversal needs both ``__dict__`` and ``_modules``: torch keeps children in
    ``_modules``, so a walk that only reads ``__dict__`` reports child modules'
    tensors as unreachable (measured: a false 0.62 GiB "unowned").
    """
    if not enabled():
        return
    if not _once(f"ownership:{rank}"):
        return
    try:
        import gc

        import torch

        live = {}
        for obj in gc.get_objects():
            try:
                if not isinstance(obj, torch.Tensor) or obj.is_meta or not obj.is_cuda:
                    continue
                st = obj.untyped_storage()
                live[st.data_ptr()] = st.size()
            except Exception:
                continue

        held: dict[int, tuple[str, int]] = {}
        stack: list[tuple[object, str, int]] = []
        for label, root in (("model", model), ("speculator", speculator)):
            if root is not None:
                stack.append((root, label, 0))
        seen: set[int] = set()
        while stack:
            obj, path, depth = stack.pop()
            if id(obj) in seen:
                continue
            seen.add(id(obj))
            attrs = dict(getattr(obj, "__dict__", {}))
            children = getattr(obj, "_modules", None)
            if isinstance(children, dict):
                attrs.update({k: v for k, v in children.items() if v is not None})
            for key, value in list(attrs.items()):
                name = f"{path}.{key}"
                items = value if isinstance(value, (list, tuple)) else [value]
                for i, item in enumerate(items):
                    sub = f"{name}[{i}]" if isinstance(value, (list, tuple)) else name
                    if isinstance(item, torch.Tensor):
                        try:
                            if item.is_cuda and not item.is_meta:
                                ptr = item.data_ptr()
                                if ptr in live:
                                    held[ptr] = (sub, live[ptr])
                        except Exception:
                            pass
                    elif depth < 6 and hasattr(item, "__dict__"):
                        stack.append((item, sub, depth + 1))

        reachable = sum(size for _, size in held.values())
        total_live = sum(live.values())
        print(
            f"[vram] ownership r{rank}: live={_gib(total_live)} "
            f"reachable={_gib(reachable)} unowned={_gib(total_live - reachable)} "
            f"| weights(model_memory_usage)={_gib(weights)}",
            flush=True,
        )
        top = sorted(held.values(), key=lambda kv: -kv[1])[:8]
        for name, size in top:
            print(f"[vram] held {name}: {_gib(size)}", flush=True)
    except Exception as e:
        print(f"[vram] ownership: unavailable ({type(e).__name__}: {e})", flush=True)


def budget(
    *,
    rank: int,
    total_consumed: int,
    weights: int,
    non_torch: int,
    headroom: int,
    cudagraphs: int,
    requested: int,
    kv: int,
    live_baseline: float,
    live_now: float,
) -> None:
    """Split ``total_consumed`` into the parts the boot identity can name.

    ``residual`` here is an identity, not a guess: ``non_torch`` is defined as
    the free-memory drop minus the torch-allocated growth, so

        residual = total_consumed - weights - non_torch
                 = (torch allocated growth) - weights

    i.e. torch memory that is STILL ALLOCATED when the profile ends and that
    ``weights_memory`` does not cover.  It comes straight out of the KV budget,
    which is why a boot can offer far less KV than util appears to allow.
    """
    if not enabled():
        return
    if not _once(f"budget:{rank}"):
        return
    residual = total_consumed - weights - non_torch
    print(
        f"[vram] budget r{rank}: consumed={_gib(total_consumed)} = "
        f"weights={_gib(weights)} + non_torch={_gib(non_torch)} "
        f"+ residual={_gib(residual)}"
        f"{'  <-- unattributed, charged against KV' if residual > _GiB // 4 else ''}",
        flush=True,
    )
    print(
        f"[vram] budget r{rank}: torch live {_gib(live_baseline)} -> {_gib(live_now)} "
        f"(growth={_gib(live_now - live_baseline)}, weights={_gib(weights)}) "
        f"| headroom={_gib(headroom)} graphs={_gib(cudagraphs)} kv={_gib(kv)} "
        f"of budget={_gib(requested)}",
        flush=True,
    )


_declared: list[tuple[str, int, int]] = []


def declare(name: str, tensor: object) -> None:
    """Register a load-time reservation under a name (no reference kept).

    Reflection can only name what gc still reaches; a buffer whose owner is a
    plain attribute of an object the walk never visits reads as ``unowned`` and
    costs a boot to explain.  What a component reserves on purpose it declares
    here, so the ownership table says who booked it, and anything still
    ``unowned`` at that point is memory nobody intended to hold.
    """
    nbytes = tensor.numel() * tensor.element_size()  # type: ignore[attr-defined]
    _declared.append(
        (name, nbytes, tensor.data_ptr())  # type: ignore[attr-defined]
    )


def owners(runner: object, *, min_mib: int = 64, top: int = 14) -> None:
    """Name the biggest live tensors and who holds them (one-shot).

    An unattributed multi-GiB residual is always one of three things: a buffer
    sized by a capacity (max_model_len / max_num_batched_tokens) rather than by
    a step, weights loaded outside the measured load window, or memory that is
    not torch-tracked at all.  Shape tells them apart -- ``[max_model_len, k]``
    in fp32 is unmissable -- so this prints shape, dtype and the attribute path
    that holds each large tensor.  Anything reachable only through gc gets
    ``unowned``, which is itself the answer (raw cudaMalloc or a dead reference).
    """
    if not enabled():
        return
    if not _once("owners"):
        return
    try:
        _owners_inner(runner, min_mib=min_mib, top=top)
    except Exception as e:  # a debug site must never cost the boot it is measuring
        print(f"[vram] owners: unavailable ({type(e).__name__}: {e})", flush=True)


def _owners_inner(runner: object, *, min_mib: int, top: int) -> None:
    import gc

    import torch

    floor = min_mib * 1024 * 1024
    held: dict[int, str] = {}

    def note(tensor: object, name: str) -> None:
        ptr = getattr(tensor, "data_ptr", None)
        if callable(ptr):
            try:
                # Only CUDA tensors may claim a name here.  The qwen3.8 PLE
                # ngram table is a 23.84 GiB *pinned host* parameter
                # (ngram_embedding.py logs weight_device=cpu, pinned=True);
                # letting it register put that impossible number on a CUDA row.
                if getattr(tensor, "is_cuda", False):
                    held[ptr()] = name
            except Exception:
                pass

    def walk(obj: object, prefix: str, depth: int) -> None:
        if obj is None or depth > 3:
            return
        for key, value in list(getattr(obj, "__dict__", {}).items()):
            name = f"{prefix}.{key}"
            if isinstance(value, torch.Tensor):
                note(value, name)
            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    if isinstance(item, torch.Tensor):
                        note(item, f"{name}[{i}]")
            elif value is not None and not isinstance(
                value, (str, int, float, bool, bytes, dict)
            ) and hasattr(value, "__dict__"):
                cls = type(value).__name__
                if depth < 3 and any(
                    tag in cls or tag in key
                    for tag in ("Runner", "Proposer", "Drafter", "Speculat", "spec", "draft")
                ):
                    walk(value, name, depth + 1)

    walk(runner, "runner", 0)
    # A declared reservation is named by its owner, not by whatever the walk
    # happens to reach, so the table can tell "booked" from "found".
    for name, _, ptr in _declared:
        held[ptr] = f"declared:{name}"
    model = getattr(runner, "model", None)
    if model is not None:
        for method in ("named_parameters", "named_buffers"):
            try:
                for name, tensor in getattr(model, method)():
                    note(tensor, f"model.{name}")
            except Exception:
                pass
        # lk_moe hangs its expert buffers off layer objects as plain
        # attributes, so they are neither parameters nor buffers and stayed
        # "unowned" -- which is exactly where a multi-GiB resident cache hides.
        # Every tensor attribute of every module gets its module path instead.
        try:
            for mod_name, module in model.named_modules():
                for attr, value in list(getattr(module, "__dict__", {}).items()):
                    path = f"model.{mod_name}.{attr}" if mod_name else f"model.{attr}"
                    if isinstance(value, torch.Tensor):
                        note(value, path)
                    elif isinstance(value, (list, tuple)):
                        for i, item in enumerate(value):
                            if isinstance(item, torch.Tensor):
                                note(item, f"{path}[{i}]")
        except Exception:
            pass

    buckets: dict[tuple, list] = {}
    # Keyed by STORAGE, not by tensor: numel() x element_size() is not a VRAM
    # measurement.  Views would be counted once per view, and a quantized or
    # lazily-sharded parameter can report a size larger than the card -- the
    # qwen3.8 PLE ngram table says (160000768, 160) fp8 = 23.84 GiB while the
    # whole card is 15.52 and torch's own live counter says 10.65.  The
    # allocator's storage size is the number that can be summed.
    seen: set[int] = set()
    virtual: dict[str, int] = {}
    for obj in gc.get_objects():
        try:
            if not isinstance(obj, torch.Tensor) or obj.is_meta or not obj.is_cuda:
                continue
            # Order matters: is_meta/is_cuda are safe on FakeTensor and
            # FunctionalTensor (left behind by torch.compile tracing), data_ptr
            # is not -- it raises RuntimeError on them.  Read everything inside
            # the try, and never let one odd object abort the walk.
            storage = obj.untyped_storage()
            skey = storage.data_ptr()
            size = storage.size()
            name = held.get(obj.data_ptr(), "unowned")
            key = (tuple(obj.shape), str(obj.dtype), name, str(obj.device))
        except Exception:
            continue
        if skey in seen:
            continue
        seen.add(skey)
        if size < floor:
            continue
        row = buckets.setdefault(key, [0, 0])
        row[0] += 1
        row[1] += size
        try:
            reported = obj.numel() * obj.element_size()
        except Exception:
            reported = size
        if reported > 2 * max(size, 1) and reported > floor:
            # a view or a quantized/lazy parameter: it does not hold `reported`
            virtual[name] = virtual.get(name, 0) + reported

    print(
        f"[vram] owners: live cuda tensors >= {min_mib} MiB, grouped by "
        f"(shape, dtype, holder), top {top} of {len(buckets)} groups",
        flush=True,
    )
    for name, nbytes, ptr in _declared:
        if ptr not in seen:
            print(
                f"[vram] declared {name}: {_gib(nbytes)} is not live -- freed "
                f"after init, or never allocated on this device",
                flush=True,
            )
    print(
        f"[vram] declared reservations: {len(_declared)} = "
        f"{_gib(sum(b for _, b, _ in _declared))}",
        flush=True,
    )
    total = 0
    for (shape, dtype, name, device), (count, size) in sorted(
        buckets.items(), key=lambda kv: -kv[1][1]
    )[:top]:
        if size > _device_total():
            # Cannot be resident: a host/pinned or lazily-materialised tensor
            # that still reports a CUDA storage.  Naming it is useful; summing
            # it is not.
            print(
                f"[vram] owner {name}: {count} x {shape} {dtype} on {device} "
                f"reports {_gib(size)} > the device -- host/pinned, NOT summed",
                flush=True,
            )
            continue
        total += size
        print(
            f"[vram] owner {name}: {count} x {shape} {dtype} on {device} "
            f"= {_gib(size)}",
            flush=True,
        )
    print(
        f"[vram] owner listed above: {_gib(total)} of "
        f"{_gib(sum(v[1] for v in buckets.values()))} in {len(buckets)} groups "
        f"(sizes are allocator storage bytes)",
        flush=True,
    )
    for name, reported in sorted(virtual.items(), key=lambda kv: -kv[1])[:6]:
        print(
            f"[vram] owner {name}: reports {_gib(reported)} but is a view or a "
            f"quantized/lazy parameter -- NOT VRAM, do not add it in",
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


def _device_total() -> int:
    import torch

    try:
        return torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).total_memory
    except Exception:
        return 1 << 62
