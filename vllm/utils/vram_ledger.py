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


def once(key: str) -> bool:
    """True the first time a boot asks for this line, False off or afterwards."""
    return enabled() and _once(key)


def _once(key: str) -> bool:
    if key in _seen:
        return False
    _seen.add(key)
    return True


def _gib(value: float) -> str:
    return f"{value / _GiB:.2f}"


def _live() -> tuple[float, float, float, float]:
    """(allocated, reserved, peak_allocated, free) in GiB, torch's own view."""
    import torch

    if not torch.cuda.is_available():
        return (0.0, 0.0, 0.0, 0.0)
    free, _total = torch.cuda.mem_get_info()
    return (
        torch.cuda.memory_allocated() / _GiB,
        torch.cuda.memory_reserved() / _GiB,
        torch.cuda.max_memory_allocated() / _GiB,
        free / _GiB,
    )


_UNDECLARED_LIMIT = 1024**3 // 10


def torch_other(live_now: float, live_baseline: float, weights: int) -> int:
    """Resident torch memory that is not weights -- one expression, one home.

    The loading window is the only thing that calls a tensor a weight, so a cache
    a module fills at construction is torch memory yet no weight, and it comes
    straight out of what KV may use.
    """
    return int(live_now - live_baseline) - weights


def undeclared(
    resident: int, weights: int, other: int, external: int, cached: int
) -> int:
    """The one unknown this account allows, and it is asserted small.

    ``resident`` is what one free-memory window lost, so whatever its terms do
    not name is reservation the engine never asked for -- allocator fragments or
    pool mappings.  It is reported as its own term and never folded into KV; the
    segments torch keeps for reuse are ``cached``, read, so they cannot land here.
    """
    return resident - weights - other - external - cached


def boot(
    *,
    rank: int,
    total: int,
    util: float,
    budget: int,
    resident: int,
    weights: int,
    external: int,
    allocator_cached: int,
    alloc_retries: int,
    ooms: int,
    transient_headroom: int,
    observed_headroom: int,
    card_peak_bytes: int,
    declared_headroom: int,
    declared_terms: tuple = (),
    cudagraphs: int,
    tail: int,
    free_now: int,
    live_baseline: float,
    live_now: float,
    runner: object = None,
) -> None:
    """One instant, one subtracted term: the KV figure printed is the MAPPED
    ceiling the budget spares; what may be COMMITTED is the pool's line to say.

    Every term is read, none is solved for: ``resident`` is the card's own
    free-memory delta and contains the rest, so KV cannot drift negative because
    some bytes were counted in two decompositions.
    """
    if not enabled():
        return
    other = torch_other(live_now, live_baseline, weights)
    unknown = undeclared(resident, weights, other, external, allocator_cached)
    paid = resident + transient_headroom + cudagraphs
    print(
        f"[vram] boot r{rank}: total={_gib(total)} util={util:.3f} "
        f"budget={_gib(budget)} | resident={_gib(resident)} = "
        f"weights={_gib(weights)} + torch_other={_gib(other)} + "
        f"allocator_cached={_gib(allocator_cached)} + "
        f"external={_gib(external)} + undeclared={_gib(unknown)}",
        flush=True,
    )
    print(
        f"[vram] boot r{rank}: allocator retried {alloc_retries} allocations and "
        f"recovered from {ooms} out-of-memory; either above zero is a budget that "
        f"is full, not a leak",
        flush=True,
    )
    print(
        f"[vram] boot r{rank}: headroom={_gib(transient_headroom)}"
        f" (observed={_gib(observed_headroom)}"
        f" card={_gib(card_peak_bytes)}"
        f" declared={_gib(declared_headroom)})"
        f" graphs={_gib(cudagraphs)} paid={_gib(paid)}"
        f" => kv_mapped={_gib(budget - paid)}",
        flush=True,
    )
    assert (
        transient_headroom >= observed_headroom
        and transient_headroom >= declared_headroom
    ), "headroom must not be below either term it takes the larger of"
    if declared_terms:
        assert sum(value for _, value in declared_terms) == declared_headroom, (
            "the promise and the list of terms it is summed from disagree"
        )
        print(
            f"[vram] boot r{rank}: declared = "
            + " + ".join(
                f"{name} {_gib(value)}" for name, value in sorted(declared_terms)
            ),
            flush=True,
        )
    if paid > budget:
        print(
            f"[vram] boot r{rank}: the budget pays for nothing: non-KV terms "
            f"exceed it by {_gib(paid - budget)}",
            flush=True,
        )
    if unknown > _UNDECLARED_LIMIT:
        print(
            f"[vram] boot r{rank}: {_gib(unknown)} is on the card that no term "
            f"names; this is held memory, not a KV budget",
            flush=True,
        )
        owners(runner, label=f"undeclared:{rank}")
    if observed_headroom > declared_headroom:
        print(
            f"[vram] boot r{rank}: a step peaked {_gib(observed_headroom)} and the "
            f"declarations name {_gib(declared_headroom)}: "
            f"{_gib(observed_headroom - declared_headroom)} of a step is charged to "
            f"no shape this boot can read",
            flush=True,
        )
        owners(runner, label=f"unnamed-step-peak:{rank}")
    print(
        f"[vram] boot r{rank}: tail(only reserve)={_gib(tail)} "
        f"free_now={_gib(free_now)}; a step needing more than tail OOMs",
        flush=True,
    )


def profile_exit(result: object, runner: object = None) -> None:
    """One line at the window's end: what the gc swept and what the peak saw.

    transient_peak_headroom is (sticky peak - allocated AFTER the exit gc); a
    GiB-scale sweep there is tensors a reference still held at the last probe,
    so it is held memory charged to headroom, not a step transient.
    """
    if not enabled():
        return
    if not _once("profile_exit"):
        return
    swept = (result.pre_gc.torch_allocated - result.after_profile.torch_allocated) / _GiB
    _, _, peak, free = _live()
    print(
        f"[vram] profile_exit: peak={peak:.2f} "
        f"alloc={_gib(result.after_profile.torch_allocated)} "
        f"pre_gc_alloc={_gib(result.pre_gc.torch_allocated)} "
        f"swept={swept:.2f} free={free:.2f}",
        flush=True,
    )
    if swept > 0.5:
        owners(runner, min_mib=256, label="profile_exit")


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
    alloc, res, peak, _ = _live()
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


_PHASES: dict[str, tuple[float, float, float, float]] = {}
_PHASE_STEPS: dict[str, int] = {}
# Largest card-level step peak seen in a windowed phase (profile:*).
_CARD_PEAK_BYTES = 0


def phase_begin(label: str) -> None:
    """Mark the start of one weight-loading phase (paired with phase_end)."""
    if not enabled():
        return
    try:
        _PHASES[label] = _live()
    except Exception as e:  # a debug site must never cost the boot it is measuring
        print(f"[vram] phase_begin: unavailable ({type(e).__name__}: {e})", flush=True)


def phase_end(label: str, every: int = 1) -> None:
    """One weight phase, both accounts: what torch moved and what the card moved.

    ``torch`` is the live-set delta and ``card`` the free-memory drop, so
    ``untracked`` is the part no allocator accounts for -- a raw cudaMalloc or a
    mapping the engine never registered -- which is what later surfaces as a
    hole in the KV budget.  ``every`` collapses a phase that repeats per tensor
    or per module so the phase itself stays readable.
    """
    if not enabled():
        return
    try:
        start = _PHASES.pop(label, None)
        if start is None:
            print(f"[vram] phase {label}: nothing marked to measure against")
            return
        _PHASE_STEPS[label] = _PHASE_STEPS.get(label, 0) + 1
        if (_PHASE_STEPS[label] - 1) % max(every, 1):
            return
        live, reserved, peak, free = _live()
        torch_delta = live - start[0]
        card_delta = start[3] - free
        reserved_delta = reserved - start[1]
        # torch's own segment growth reclaims at the window's empty_cache, so
        # only what survives the reservation is outside-torch.
        outside = card_delta - reserved_delta
        global _CARD_PEAK_BYTES
        if label.startswith("profile:"):
            _CARD_PEAK_BYTES = max(_CARD_PEAK_BYTES, int(outside * _GiB))
        print(
            f"[vram] phase {label} {_PHASE_STEPS[label]:3d}: torch={torch_delta:.2f} "
            f"card={card_delta:.2f} reserved={reserved_delta:+.2f} "
            f"outside_torch={outside:.2f} live={live:.2f} peak={peak:.2f} "
            f"free={free:.2f}",
            flush=True,
        )
    except Exception as e:  # a debug site must never cost the boot it is measuring
        print(f"[vram] phase_end: unavailable ({type(e).__name__}: {e})", flush=True)


_STEPS: dict[str, int] = {}


def pool_step(label: str) -> None:
    """Running pool account at a weight post-processing step, once per layer.

    Sleep mode holds a pool's freed segments until the pool sleeps, so mapped
    minus live -- not the peak -- is what decides whether a boot fits.
    """
    if not enabled():
        return
    try:
        import torch

        from vllm.device_allocator.cumem import CuMemAllocator

        mapped = sum(
            data.handle[1]
            for data in CuMemAllocator.get_instance().pointer_to_data.values()
        )
        _STEPS[label] = _STEPS.get(label, 0) + 1
        print(
            f"[vram] pool_step {label} {_STEPS[label]:3d}: mapped {_gib(mapped)}"
            f" live {_gib(torch.cuda.memory_allocated())}",
            flush=True,
        )
    except Exception as e:  # a debug site must never cost the boot it is measuring
        print(f"[vram] pool_step: unavailable ({type(e).__name__}: {e})", flush=True)


def owners(
    runner: object, *, min_mib: int = 64, top: int = 14, label: str = "owners"
) -> None:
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
    if not _once(f"owners:{label}"):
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
                # Only CUDA tensors may claim a name here: a pinned host
                # parameter would put an impossible number on a CUDA row.
                if not getattr(tensor, "is_cuda", False):
                    return
                held[ptr()] = name
                # Name the storage too: gc often reaches an anonymous view first,
                # and only the holder can say who booked those bytes.
                storage = getattr(tensor, "untyped_storage", None)
                if callable(storage):
                    held[storage().data_ptr()] = name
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
        # attributes, so a multi-GiB resident cache would hide as "unowned".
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
    # Keyed by STORAGE: numel x itemsize double-counts views and can exceed
    # the card for quantized/lazily-sharded params; only storage size sums.
    seen: set[int] = set()
    virtual: dict[str, int] = {}
    # Two passes: stamping the first object gc reaches -- often a temporary no
    # module holds -- made module-held weights print as "unowned" as well.
    named: dict[int, tuple] = {}
    for obj in gc.get_objects():
        try:
            if not isinstance(obj, torch.Tensor) or obj.is_meta or not obj.is_cuda:
                continue
            # Order matters: is_meta/is_cuda are safe on FakeTensor and
            # FunctionalTensor; data_ptr is not -- read it inside the try.
            storage = obj.untyped_storage()
            skey = storage.data_ptr()
            size = storage.size()
            name = held.get(obj.data_ptr()) or held.get(skey)
        except Exception:
            continue
        found = named.get(skey)
        if found is None:
            seen.add(skey)
            named[skey] = (size, obj, name)
        elif name is not None and found[2] is None:
            named[skey] = (found[0], obj, name)
    for size, obj, holder in named.values():
        name = holder or "unowned"
        if size < floor:
            continue
        key = (tuple(obj.shape), str(obj.dtype), name, str(obj.device))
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
            # that still reports CUDA storage. Naming helps; summing does not.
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
    # Closes the account: live + allocator-cached + outside-torch = the card.
    free_now, device_total = torch.cuda.mem_get_info()
    reserved = torch.cuda.memory_reserved()
    mapped: dict[str, int] = {}
    from vllm.device_allocator.cumem import CuMemAllocator

    for data in CuMemAllocator.get_instance().pointer_to_data.values():
        mapped[data.tag] = mapped.get(data.tag, 0) + data.handle[1]
    print(
        f"[vram] totals: live {_gib(torch.cuda.memory_allocated())}"
        f" cached {_gib(reserved - torch.cuda.memory_allocated())}"
        f" reserved {_gib(reserved)}"
        f" outside torch {_gib(device_total - free_now - reserved)}"
        f" of {_gib(device_total)} (free now {_gib(free_now)})",
        flush=True,
    )
    print(
        "[vram] pool mapped: "
        + " ".join(f"{tag}={_gib(size)}" for tag, size in sorted(mapped.items()))
        + " (a pool never gives a mapping back until it sleeps)",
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
    alloc, res, peak, _ = _live()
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


def step_peak_bytes() -> int:
    """What one profiled step took off the CARD, not what torch allocated.

    A raw cudaMalloc or pool mapping inside the forward never shows in torch's
    peak; the free-memory drop sees it, and it competes with KV just the same.
    """
    return _CARD_PEAK_BYTES


_STAGE: dict | None = None
_STAGE_PRINT_MIB = 8.0


def _stage_tensors(values):
    import torch

    for v in values:
        if isinstance(v, torch.Tensor):
            yield v
        elif isinstance(v, (list, tuple)):
            yield from _stage_tensors(v)


def _stage_note(name: str, kind: str, values) -> None:
    """One component boundary, both accounts, relative to the window start."""
    st = _STAGE
    if st is None:
        return
    import torch

    tensors = [t for t in _stage_tensors(values) if t.is_cuda and t.dim()]
    if not st["rows"] and kind == "in" and tensors:
        st["rows"] = max(t.size(0) for t in tensors)
    carries = st["rows"] != 0 and any(
        t.size(0) == st["rows"] for t in tensors if t.dim()
    )
    alloc = torch.cuda.memory_allocated() / _GiB
    free = torch.cuda.mem_get_info()[0] / _GiB
    st["min_free"] = min(st["min_free"], free)
    advanced = alloc > st["peak"] + st["print_mib"] / 1024
    if kind == "out" and (carries or advanced):
        st["peak"] = max(st["peak"], alloc)
        moved = advanced or free <= st["last_free"] - st["print_mib"] / 1024
        st["last_free"] = free
        if moved or st["count"] < 24:
            st["count"] += 1
            print(
                f"[vram] stage {name} {kind}: live={alloc - st['alloc0']:+.3f} "
                f"peak={st['peak'] - st['alloc0']:+.3f} free={free:.3f} "
                f"rows={st['rows']}\n",
                end="",
                flush=True,
            )


def stage_begin(model, max_depth: int = 4) -> None:
    """Measure a forward per component: entry/exit of every shallow module."""
    if not enabled():
        return
    import torch

    st = {
        "alloc0": torch.cuda.memory_allocated() / _GiB,
        "peak": torch.cuda.memory_allocated() / _GiB,
        "min_free": torch.cuda.mem_get_info()[0] / _GiB,
        "last_free": torch.cuda.mem_get_info()[0] / _GiB,
        "rows": 0,
        "count": 0,
        "handles": [],
        "print_mib": _STAGE_PRINT_MIB,
    }
    _set_stage(st)
    for name, module in model.named_modules():
        if not name or name.count(".") > max_depth:
            continue
        st["handles"].append(
            module.register_forward_pre_hook(_stage_hook(name, "in"), with_kwargs=True)
        )
        st["handles"].append(
            module.register_forward_hook(_stage_hook(name, "out"))
        )


def _set_stage(st: dict) -> None:
    global _STAGE
    _STAGE = st


def _stage_hook(name: str, kind: str):
    def pre(module, args, kwargs):
        _stage_note(name, kind, list(args) + list(kwargs.values()))

    def post(module, args, output):
        _stage_note(name, kind, output if isinstance(output, tuple) else [output])

    return pre if kind == "in" else post


def stage_end() -> None:
    """Close the component window, reporting what it never let go of."""
    st = _STAGE
    if st is None:
        return
    import torch

    for handle in st["handles"]:
        handle.remove()
    alloc = torch.cuda.memory_allocated() / _GiB
    free = torch.cuda.mem_get_info()[0] / _GiB
    print(
        f"[vram] stage_end: live={alloc - st['alloc0']:+.3f}"
        f" peak={st['peak'] - st['alloc0']:+.3f}"
        f" low_free={st['min_free']:.3f} end_free={free:.3f}"
        f" rows={st['rows']}\n",
        end="",
        flush=True,
    )
    _set_stage(None)
