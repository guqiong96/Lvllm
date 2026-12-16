# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Centralized environment registry for the lk_moe integration.

This is the single source of truth for every ``LK_*`` switch in vLLM.  It
mirrors the ``sglang.srt.environ`` / ``sglang.srt.utils.common`` lk_moe
convention:

* every knob is declared once as an ``Env*`` descriptor (``.get()``,
  ``.is_set()``, ``.set()``, ``.override()``);
* historical ``LVLLM_*`` spellings are migrated to their ``LK_*`` names at
  import time, so existing launch scripts keep working;
* call sites consume a single snapshot from :func:`get_lk_moe_config`, or
  the small predicate helpers below -- never ``os.getenv`` directly.

The module is intentionally stdlib-only so it can be imported very early.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import warnings

import torch
from contextlib import contextmanager
from typing import Any


logger = logging.getLogger(__name__)


class EnvField:
    """Base descriptor for one environment variable."""

    def __init__(self, default: Any):
        self.default = default

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    def parse(self, value: str) -> Any:
        raise NotImplementedError

    def _resolve_default(self) -> Any:
        return self.default() if callable(self.default) else self.default

    def get(self) -> Any:
        value = os.getenv(self.name)
        if value is None:
            return self._resolve_default()
        try:
            return self.parse(value)
        except ValueError as exc:
            default = self._resolve_default()
            warnings.warn(
                f'Invalid value for {self.name}: {exc}, using default "{default}"'
            )
            return default

    def is_set(self) -> bool:
        return self.name in os.environ

    def set(self, value: Any) -> None:
        os.environ[self.name] = str(value)

    def override(self, value: Any):
        @contextmanager
        def _ctx():
            backup = os.environ.get(self.name)
            self.set(value)
            try:
                yield
            finally:
                if backup is None:
                    os.environ.pop(self.name, None)
                else:
                    os.environ[self.name] = backup

        return _ctx()

    def clear(self) -> None:
        os.environ.pop(self.name, None)

    def __bool__(self) -> bool:
        raise RuntimeError(
            f"Please use `envs.{self.name}.get()` instead of `envs.{self.name}`"
        )


class EnvBool(EnvField):
    def parse(self, value: str) -> bool:
        value = value.lower()
        if value in ("true", "1", "yes", "y"):
            return True
        if value in ("false", "0", "no", "n"):
            return False
        raise ValueError(f'"{value}" is not a valid boolean value')


class EnvInt(EnvField):
    def parse(self, value: str) -> int:
        try:
            return int(value)
        except ValueError as exc:
            raise ValueError(f'"{value}" is not a valid integer value') from exc


class EnvFloat(EnvField):
    def parse(self, value: str) -> float:
        try:
            return float(value)
        except ValueError as exc:
            raise ValueError(f'"{value}" is not a valid float value') from exc


class EnvStr(EnvField):
    def parse(self, value: str) -> str:
        return value


# Historical LVLLM_* names are auto-renamed to the unified LK_* names once at
# import, so existing scripts keep working (both set -> LK_* wins).
_LK_ENV_RENAMES = {
    "LVLLM_MOE_NUMA_ENABLED": "LK_MOE_HYBRID_ENABLED",
    "LVLLM_ENABLE_NUMA_INTERLEAVE": "LK_NUMA_INTERLEAVE",
    "LVLLM_GPU_PREFILL_MIN_BATCH_SIZE": "LK_GPU_PREFILL_MIN_TOKENS",
    "LVLLM_GPU_RESIDENT_MOE_LAYERS": "LK_GPU_RESIDENT_MOE_LAYERS",
    "LVLLM_GPU_RESIDENT_MOE_LAYERS_SPEC": "LK_GPU_RESIDENT_MOE_LAYERS_SPEC",
    "LVLLM_GPU_RESIDENT_MOE_LAYERS_MTP": "LK_GPU_RESIDENT_MOE_LAYERS_MTP",
    "LVLLM_GPU_RESIDENT_MOE_LAYERS_DSPARK": "LK_GPU_RESIDENT_MOE_LAYERS_DSPARK",
    "LVLLM_ENABLE_MOE_LAYERWISE_LOAD": "LK_MOE_LAYERWISE_LOAD",
    "LVLLM_PLE_WHOLE_WINDOW": "LK_PLE_WHOLE_WINDOW",
}


def migrate_lk_env_vars() -> None:
    for legacy, current in _LK_ENV_RENAMES.items():
        value = os.environ.pop(legacy, None)
        if value is None:
            continue
        if current not in os.environ:
            os.environ[current] = value
        logger.warning(
            "lk_moe: env %s was renamed to %s%s",
            legacy,
            current,
            " (renamed value dropped, both were set)"
            if current in os.environ and os.environ[current] != value
            else "",
        )


class LKMoEEnvs:
    """Every lk_moe knob, declared once (env var name == attribute name)."""

    # Master switch and CPU/NUMA tier.
    LK_MOE_HYBRID_ENABLED = EnvBool(False)
    LK_NUMA_INTERLEAVE = EnvBool(True)
    LK_MOE_LAYERWISE_LOAD = EnvBool(False)
    LK_THREAD_BINDING = EnvStr("NUMA_NODE")
    LK_POWER_SAVING = EnvBool(False)

    # Layer placement.
    LK_GPU_RESIDENT_MOE_LAYERS = EnvStr(None)
    LK_GPU_RESIDENT_MOE_LAYERS_SPEC = EnvStr(None)
    LK_GPU_RESIDENT_MOE_LAYERS_MTP = EnvStr(None)
    LK_GPU_RESIDENT_MOE_LAYERS_DSPARK = EnvStr(None)

    # GPU prefill tier, on out of the box at sglang parity: the value is the batch
    # gate, the smallest prompt where the GPU engine wins over the CPU path.
    LK_GPU_PREFILL_MIN_TOKENS = EnvInt(1024)
    LK_GPU_PREFILL_ENGINE = EnvStr("cutlass")
    LK_GPU_PREFILL_SUB_M = EnvInt(0)
    LK_GPU_PREFILL_D_SLOTS = EnvInt(0)
    LK_GPU_PREFILL_WAVE_EXPERTS = EnvInt(-1)
    # The one prefill precision knob (sglang parity, lk_moe >= 2.8.5): resolved
    # per layer against the (engine x mode) matrix below.
    LK_GPU_PREFILL_QUANT = EnvStr("w4a16")
    # RETIRED by LK_GPU_PREFILL_QUANT. Declared only so a script that still sets
    # it fails at boot with a pointer instead of silently doing nothing.
    LK_GPU_PREFILL_SM120_W4A4 = EnvBool(False)
    LK_PP_DEBUG = EnvBool(False)
    # Framework-side only: NOT LK_PP_DEBUG, which is also passed into lk_moe's
    # config and there allocates debug buffers out of the slack a tier needs for KV.
    LK_GPU_PREFILL_CHECK = EnvBool(False)

    # Expert pool (CPU/GPU staging membership).
    LK_POOL_SLOTS = EnvInt(0)
    # Slots a DRAFT layer admits to (0 = the same as LK_POOL_SLOTS).  Keep it
    # >= top_k: a draft row needs its top_k experts resident at once.
    LK_POOL_DRAFT_SLOTS = EnvInt(0)
    LK_POOL_WINDOW = EnvInt(32)
    LK_POOL_INFLIGHT = EnvInt(16)
    LK_POOL_DECODE = EnvStr(None)
    LK_POOL_LOG = EnvInt(0)
    LK_ROUTE_PROBE = EnvBool(False)
    # Diagnostics (sglang L2 extensions): pool decode split determinism/probe.
    LK_POOL_DET_SPLIT = EnvBool(False)
    LK_POOL_SPLIT_PROBE = EnvBool(False)
    # The host half stages a decode row's roundings where the GPU kernels do
    # (NGK chunks of KS iterations); OFF, a row depends on which half took it.
    LK_POOL_ROW_CONTRACT = EnvBool(False)
    # The compensated fold without the staging: not a valid configuration, so
    # unset (the default) means "follow LK_POOL_ROW_CONTRACT".
    LK_POOL_EXPLICIT_SUM = EnvStr(None)
    # Publish a claim from the step AFTER it was issued, so the split follows
    # the routing history rather than DMA completion timing.
    LK_POOL_PUBLISH_AGE = EnvBool(False)
    # Join the two halves of a decode row in fp64 and round once.  Needs
    # LK_POOL_ROW_CONTRACT, which is what keeps a residual worth joining.
    LK_POOL_LANE_JOIN = EnvBool(False)
    # Per-decode-step "how many rows did each half take" line; costs a
    # pool_stats() read per step, so it is not what LK_POOL_LOG means.
    LK_POOL_STEP_LOG = EnvBool(False)

    # Draft verify / mailbox / misc.
    LK_VERIFY_RESIDENT = EnvInt(1)
    LK_VERIFY_PUMP = EnvBool(False)
    LK_HF_MBOX = EnvInt(1)
    # The per-step state dumps ([qsa-dump], [qsa-write], [split], [ckpt],
    # [sc-plan], [mamba-align], [gdn-state]): off, none of them print.
    LK_DIAG_DUMPS = EnvBool(False)
    # Run a PLE window as one conv over the whole window instead of one block per
    # row.  On: the dense path's own shape; off: the blocked loop, for A/B.
    LK_PLE_WHOLE_WINDOW = EnvBool(True)
    # Sync between every stage of a forward and name the stage an asynchronous
    # fault lands after: the only way to place a fault the stream hides.
    LK_SYNC_STAGES = EnvBool(False)
    # Attribute every boot-time GiB to the holder that took it (vram_ledger).
    LK_VRAM_LEDGER = EnvBool(False)
    # Control for the banding census: <SITE>'s stage runs monolithic instead of
    # per band. A census PASS means nothing unless switching a site makes it FAIL.
    LK_SUPER_CHUNK_NO_LOOPS = EnvBool(False)
    # Report every live block wider than the inner width, so a stage that never
    # got the plan is read off the log instead of guessed at.
    LK_SUPER_CHUNK_CENSUS = EnvBool(False)
    # Report the first stage whose output holds a non-finite value. Each probe
    # syncs, so it is a run mode rather than something a step always pays for.
    LK_SUPER_CHUNK_TRACE = EnvBool(False)

    # Engram rows served from the checkpoint file by the lk_moe N1 filler: the
    # table is never materialized, so the rows live only in the safetensors shard.
    LK_ENGRAM_NVME = EnvBool(False)
    # Budgets are MB here; the byte conversion lives in the accessors below.
    LK_ENGRAM_NVME_CACHE_MB = EnvInt(1024)
    LK_ENGRAM_NVME_STAGING_MB = EnvInt(128)
    # Pread through an O_DIRECT descriptor: no page cache, so the table's bytes
    # are not doubled in host RAM. Only ever on when an NVMe arm is.
    LK_NVME_DIRECT = EnvBool(False)
    # Past this wait the completion gate flags err (a slow-disk signal) and keeps
    # waiting: the gate never releases on time.
    LK_ENGRAM_GATE_SOFT_US = EnvInt(300_000)
    # The lsglang spelling of the same budget: still honoured, so a mirror of one
    # of its launch scripts means what it says.
    LK_NVME_CACHE_MB = EnvInt(1024)


envs = LKMoEEnvs()

migrate_lk_env_vars()

_gpu_prefill_min_tokens_override: int | None = None

# --------------------------------------------------------------------------
# Prefill precision: one knob (LK_GPU_PREFILL_QUANT), one validity table, named
# as in sglang so one recipe line means the same thing in both stacks.
# --------------------------------------------------------------------------
# The only two names the knob accepts.  `auto` was retired 2026-11-18 on both
# stacks: an alias that picks a precision for you is a second knob.
GPU_PREFILL_QUANT_MODES = ("w4a16", "w4a4")

# THE validity table: (engine, requested mode) -> requirements.
#
#   frozenset()   always implementable by that engine
#   {"sm120"}     SM120 family only; {"nvfp4"} NVFP4 weights only
#
# A pair absent from the table is NOT implemented: the request warns and degrades
# to a correct safe mode, because precision is a speed setting, not a promise.
#
# The entries below are the whole engine x mode answer, so they are not repeated
# here: an absent pair is an engine limit, not a TODO.
_PREFILL_QUANT_MATRIX = {
    ("cutlass", "w4a16"): frozenset(),
    ("cutlass", "w4a4"): frozenset({"sm120"}),
    ("triton", "w4a16"): frozenset(),
    ("flashinfer", "w4a16"): frozenset({"sm120"}),
    ("flashinfer", "w4a4"): frozenset({"sm120", "nvfp4"}),
}
# The two families the precision knob can address at all: W4A16 / W4A4 say how
# 4-bit weights are read and what the activations are quantised to.
_QUANT_KNOB_FORMATS = ("nvfp4", "mxfp4")
# What a layer runs when the knob does not address it: a checkpoint that is not
# 4-bit has no 4-bit mode to choose, so the request is about another layer.
_PREFILL_QUANT_BY_FORMAT = {
    "nvfp4": "w4a16", "mxfp4": "w4a16", "fp8": "w8a16", "bf16": "w16a16",
}
_PREFILL_QUANT_NOTED: set[tuple] = set()
_PREFILL_QUANT_LEGAL = {
    "nvfp4": ("w4a4", "w4a8", "w4a16"),
    "mxfp4": ("w4a4", "w4a8", "w4a16"),
    "fp8": ("w8a8", "w8a16"),
    # A bf16 checkpoint has no 8-bit weights to name: its only mode is the
    # plain bf16 GEMM, so the safe mode says 16-bit weights, not w8a16.
    "bf16": ("w16a16",),
}
def is_sm120_device() -> bool:
    """SM120 family (5060 Ti / RTX PRO / B-series GeForce)."""
    import torch

    try:
        return torch.cuda.get_device_capability()[0] == 12
    except Exception:  # noqa: BLE001 - no CUDA (import/build-time probe)
        return False


def get_gpu_prefill_quant() -> str:
    """The requested prefill precision: one knob, resolved per layer."""
    if envs.LK_GPU_PREFILL_SM120_W4A4.get():
        raise ValueError(
            "LK_GPU_PREFILL_SM120_W4A4 is retired: set "
            "LK_GPU_PREFILL_QUANT=w4a4 instead"
        )
    quant = (envs.LK_GPU_PREFILL_QUANT.get() or "w4a16").strip().lower()
    if quant not in GPU_PREFILL_QUANT_MODES:
        raise ValueError(
            f"LK_GPU_PREFILL_QUANT={quant!r} is not one of "
            f"{GPU_PREFILL_QUANT_MODES}"
            + ("  (`auto` was retired: name the mode you want)"
               if quant == "auto" else "")
        )
    return quant


def engine_quant_supported(
    engine: str, mode: str, weight_format: str, is_sm120: bool
) -> bool:
    """Table lookup: does `engine` implement `mode` for these weights here?"""
    req = _PREFILL_QUANT_MATRIX.get((engine, mode))
    if req is None:
        return False
    return all(
        (need != "sm120" or is_sm120)
        and (need != "nvfp4" or weight_format == "nvfp4")
        for need in req
    )


def resolve_gpu_prefill_quant(
    requested: str, engine: str, weight_format: str, is_sm120: bool,
    *, explicit: bool,
) -> str:
    """The mode this layer runs. Pure table, no policy, no probing.

    Two ways to be wrong, and both stop the boot rather than running something
    quieter than what was asked for: a mode the weight format does not have, and
    a mode the engine does not implement on this device.  The second used to warn
    and fall back to the safe mode, which is how a recipe silently loses its
    precision knob and keeps looking healthy.

    `explicit` is whether the recipe set the knob: only a set knob is a request
    that some layer's weights can be at odds with.
    """
    fmt = (weight_format or "").lower()
    if fmt not in _PREFILL_QUANT_BY_FORMAT:
        raise ValueError(f"unknown prefill weight format {weight_format!r}")
    if fmt not in _QUANT_KNOB_FORMATS:
        # Not the case the doctrine forbids: the recipe was not talking about this
        # layer, so only a recipe that named the knob has anything to be told.
        safe = _PREFILL_QUANT_BY_FORMAT[fmt]
        key = (requested, fmt)
        if explicit and key not in _PREFILL_QUANT_NOTED:
            _PREFILL_QUANT_NOTED.add(key)
            warnings.warn(
                f"LK_GPU_PREFILL_QUANT={requested} does not address {fmt} expert "
                f"weights (no 4-bit weights to read) -> those layers run {safe}"
            )
        return safe
    legal = _PREFILL_QUANT_LEGAL[fmt]
    if requested not in legal:
        raise ValueError(
            f"LK_GPU_PREFILL_QUANT={requested} is not valid for {fmt} weights "
            f"(legal: {legal})"
        )
    if engine_quant_supported(engine, requested, fmt, is_sm120):
        return requested
    raise ValueError(
        f"LK_GPU_PREFILL_QUANT={requested} is not implemented by the {engine} "
        f"engine for {fmt} weights on this device "
        f"({'SM120' if is_sm120 else 'not SM120'})"
        + (
            "; the flashinfer block-scaled kernel is NVFP4-only, use "
            "LK_GPU_PREFILL_ENGINE=cutlass"
            if engine == "flashinfer" and fmt == "mxfp4"
            else ""
        )
    )

def resolve_layer_prefill_quant(weight_format: str, engine: str) -> str:
    """Resolve the knob for one layer (device capability read here, once)."""
    return resolve_gpu_prefill_quant(
        get_gpu_prefill_quant(), engine, weight_format, is_sm120_device(),
        explicit=envs.LK_GPU_PREFILL_QUANT.is_set(),
    )


@dataclasses.dataclass(frozen=True)
class LKMoEConfig:
    """Immutable snapshot of every lk_moe knob at one point in time."""

    enabled: bool
    numa_interleave: bool
    layerwise_load: bool
    thread_binding: str
    power_saving: bool
    gpu_resident_layers: str | None
    gpu_resident_layers_spec: str | None
    gpu_resident_layers_mtp: str | None
    gpu_resident_layers_dspark: str | None
    prefill_min_tokens: int
    prefill_engine: str
    prefill_sub_m: int
    prefill_d_slots: int
    prefill_wave_experts: int
    prefill_quant: str
    prefill_debug: bool
    pool_slots: int
    pool_window: int
    pool_inflight: int
    pool_decode: bool | None
    pool_log: int
    route_probe: bool
    verify_resident: int
    verify_pump: bool
    hf_mbox: int

    @property
    def gpu_prefill_enabled(self) -> bool:
        return self.enabled and self.prefill_min_tokens > 0

    @property
    def pool_enabled(self) -> bool:
        return self.enabled and self.pool_slots > 0

    @property
    def super_chunk_size(self) -> int:
        return self.prefill_sub_m if self.gpu_prefill_enabled else 0

    @property
    def prefill_engine_choice(self) -> str:
        # The three names are the whole namespace: mapping a typo to cutlass
        # would run a different engine than the recipe named.
        val = (self.prefill_engine or "").strip().lower()
        if val not in ("cutlass", "triton", "flashinfer"):
            raise ValueError(
                f"LK_GPU_PREFILL_ENGINE={self.prefill_engine!r} is not one of "
                f"cutlass / triton / flashinfer"
            )
        return val


def _pool_decode_default() -> bool | None:
    value = envs.LK_POOL_DECODE.get()
    if value is None:
        return None
    return EnvBool(False).parse(value)


def get_lk_moe_config() -> LKMoEConfig:
    """Return the single centralized snapshot consumed by vLLM code.

    The registry itself stays live (``envs.*.get()`` reads the process
    environment); callers should take one snapshot per layer construction so
    a layer never observes a half-updated environment.
    """
    return LKMoEConfig(
        enabled=envs.LK_MOE_HYBRID_ENABLED.get(),
        numa_interleave=envs.LK_NUMA_INTERLEAVE.get(),
        layerwise_load=envs.LK_MOE_LAYERWISE_LOAD.get(),
        thread_binding=envs.LK_THREAD_BINDING.get(),
        power_saving=envs.LK_POWER_SAVING.get(),
        gpu_resident_layers=envs.LK_GPU_RESIDENT_MOE_LAYERS.get(),
        gpu_resident_layers_spec=envs.LK_GPU_RESIDENT_MOE_LAYERS_SPEC.get(),
        gpu_resident_layers_mtp=envs.LK_GPU_RESIDENT_MOE_LAYERS_MTP.get(),
        gpu_resident_layers_dspark=envs.LK_GPU_RESIDENT_MOE_LAYERS_DSPARK.get(),
        prefill_min_tokens=get_gpu_prefill_min_tokens(),
        prefill_engine=envs.LK_GPU_PREFILL_ENGINE.get(),
        prefill_sub_m=envs.LK_GPU_PREFILL_SUB_M.get(),
        prefill_d_slots=envs.LK_GPU_PREFILL_D_SLOTS.get(),
        prefill_wave_experts=get_prefill_wave_experts(),
        prefill_quant=get_gpu_prefill_quant(),
        prefill_debug=envs.LK_PP_DEBUG.get(),
        pool_slots=envs.LK_POOL_SLOTS.get(),
        pool_window=max(8, envs.LK_POOL_WINDOW.get()),
        pool_inflight=envs.LK_POOL_INFLIGHT.get(),
        pool_decode=_pool_decode_default(),
        pool_log=envs.LK_POOL_LOG.get(),
        route_probe=envs.LK_ROUTE_PROBE.get(),
        verify_resident=envs.LK_VERIFY_RESIDENT.get(),
        verify_pump=envs.LK_VERIFY_PUMP.get(),
        hf_mbox=envs.LK_HF_MBOX.get(),
    )


@contextmanager
def lk_prefill_frozen_chunk(stream=None):
    """Bracket one prefill forward for the cutlass GPU-prefill tier.

    lk_moe 2.8.x keeps per-layer staging rows alive only while a chunk
    window is open (``moe.prefill_window_open()``); the framework must wrap
    the whole forward so every layer of the chunk sees the same window.
    No-op when the GPU-prefill tier is off.
    """
    if not get_lk_moe_config().gpu_prefill_enabled or (
        torch.cuda.is_current_stream_capturing()
    ):
        # A frozen chunk registers host-side staging work: inside a capture that
        # invalidates it, and the tier is off during a replay anyway.
        yield
        return
    from lk_moe.prefill_cutlass import frozen_chunk

    with frozen_chunk(stream):
        yield


def lk_pool_wait_fences(stream_ptr: int) -> None:
    """Stream-wait the pump's copy fences before a graph replay.

    Identical contract to sglang's ``wait_lk_moe_pool_fences``: with the
    deterministic split on, ``publish_snapshot`` publishes claimed slots whose
    H2D copies may still be in flight on the pump stream, so the replay must
    wait on the recorded fences first. No-op unless det_split is enabled.
    """
    if not is_lk_pool_enabled():
        return
    import lk_moe

    wait = getattr(lk_moe, "pool_wait_all_fences", None)
    if wait is None:
        return
    wait(stream_ptr)


@contextmanager
def lk_pool_pump_parked():
    """Park lk_moe's expert-pool pump around CUDA-graph launches.

    The pump issues cudaMemcpyAsync from its own thread; overlapping that with
    cuGraphLaunch deadlocks inside libcuda on P2P-patched drivers (launch
    thread waits on a driver condvar while the copy threads wait on libcuda's
    rwlock). Capture must not race with those API calls either.
    """
    if not is_lk_pool_enabled():
        yield
        return
    import lk_moe

    # Pool is on, so these hooks are part of the lk_moe contract: a build without
    # them would skip the park and bring the cuGraphLaunch/copy deadlock back.
    pause = lk_moe.pool_capture_pause
    resume = lk_moe.pool_capture_resume
    pause()
    try:
        yield
    finally:
        resume()


def is_lk_moe_feature_enabled() -> bool:
    return get_lk_moe_config().enabled


def is_numa_interleave_enabled() -> bool:
    return get_lk_moe_config().numa_interleave


def get_gpu_prefill_min_tokens() -> int:
    if _gpu_prefill_min_tokens_override is not None:
        return _gpu_prefill_min_tokens_override
    return envs.LK_GPU_PREFILL_MIN_TOKENS.get()


def get_gpu_prefill_min_batch_size() -> int:
    return get_gpu_prefill_min_tokens()


def get_gpu_prefill_engine() -> str:
    return get_lk_moe_config().prefill_engine_choice


def get_super_chunk_size() -> int:
    return get_lk_moe_config().super_chunk_size


def get_forward_token_width(inner_tokens: int | None) -> int:
    # The token width of ONE forward: every reader asks here, so none of them can
    # size a token-axis buffer by a width the scheduler never admits.
    return max(inner_tokens or 0, get_super_chunk_size())


def is_ple_whole_window() -> bool:
    return bool(envs.LK_PLE_WHOLE_WINDOW.get())


def is_sync_stages() -> bool:
    return bool(envs.LK_SYNC_STAGES.get())


def is_vram_ledger_enabled() -> bool:
    return bool(envs.LK_VRAM_LEDGER.get())


def super_chunk_loops_disabled(site: str) -> bool:
    """Whether a model-side stage must run monolithic for a census run.

    The one reader of LK_SUPER_CHUNK_NO_<SITE>; a value that does not parse is an
    error rather than a silently banded stage.
    """
    if envs.LK_SUPER_CHUNK_NO_LOOPS.get():
        return True
    raw = os.getenv(f"LK_SUPER_CHUNK_NO_{site.upper()}")
    return EnvBool(False).parse(raw) if raw is not None else False


def super_chunk_census_enabled() -> bool:
    """Whether a wide forward reports the blocks above the inner width."""
    return bool(envs.LK_SUPER_CHUNK_CENSUS.get())


def super_chunk_trace_enabled() -> bool:
    """Whether each stage of a wide forward checks its own numbers."""
    return bool(envs.LK_SUPER_CHUNK_TRACE.get())


def get_pool_slots() -> int:
    return envs.LK_POOL_SLOTS.get()


def get_pool_window() -> int:
    return max(8, envs.LK_POOL_WINDOW.get())


def get_pool_inflight() -> int:
    return envs.LK_POOL_INFLIGHT.get()


def get_prefill_d_slots() -> int:
    return envs.LK_GPU_PREFILL_D_SLOTS.get()


def get_prefill_wave_experts() -> int:
    # Tier wave width, ONE geometry for all three engines: <=0 (default) puts
    # every expert in one wave, >0 takes W per wave over a 2*wave-row window.
    #
    # The knob is cutlass-only, so normalise a positive width away for the staging
    # engines here, once, rather than refuse a valid deployment.
    wave = envs.LK_GPU_PREFILL_WAVE_EXPERTS.get()
    if wave > 0:
        engine = envs.LK_GPU_PREFILL_ENGINE.get().strip().lower()
        if engine not in ("triton", "flashinfer"):
            return wave
        warnings.warn(
            f"LK_GPU_PREFILL_WAVE_EXPERTS={wave} is cutlass-only; ignoring "
            f"it for engine={engine} (auto = one wave per layer)"
        )
        return -1
    return wave


def get_verify_resident() -> int:
    return envs.LK_VERIFY_RESIDENT.get()


def is_verify_pump_enabled() -> bool:
    return envs.LK_VERIFY_PUMP.get()


def get_hf_mbox() -> int:
    return envs.LK_HF_MBOX.get()


def get_pool_log() -> int:
    return envs.LK_POOL_LOG.get()


def is_lk_gpu_prefill_enabled() -> bool:
    return get_lk_moe_config().gpu_prefill_enabled


def is_lk_moe_use_gpu_prefill() -> bool:
    return is_lk_gpu_prefill_enabled()


def is_lk_pool_enabled() -> bool:
    return get_lk_moe_config().pool_enabled


def is_lk_pool_decode_enabled() -> bool:
    config = get_lk_moe_config()
    if not config.enabled:
        return False
    if config.pool_decode is not None:
        return config.pool_decode
    return config.pool_enabled


def resolve_gpu_prefill_quant_for_layer(weight_format: str) -> str:
    """The prefill precision one layer runs, from the single knob.

    The retired ``LK_GPU_PREFILL_SM120_W4A4`` used to be a bare switch plus a
    device check at the call site; the request/fallback policy now lives in the
    validity table above, so callers only ever see a resolved mode.
    """
    return resolve_layer_prefill_quant(
        weight_format, get_lk_moe_config().prefill_engine_choice
    )


def is_lk_pool_det_split_enabled() -> bool:
    return bool(get_lk_moe_config().enabled and envs.LK_POOL_DET_SPLIT.get())


def lk_pool_split_probe_enabled() -> bool:
    return bool(get_lk_moe_config().enabled and envs.LK_POOL_SPLIT_PROBE.get())


def is_lk_pool_row_contract_enabled() -> bool:
    return bool(get_lk_moe_config().enabled and envs.LK_POOL_ROW_CONTRACT.get())


def is_lk_pool_explicit_sum_enabled() -> bool:
    """The compensated fold on its own; unset follows the row contract."""
    raw = envs.LK_POOL_EXPLICIT_SUM.get()
    if raw is None:
        return is_lk_pool_row_contract_enabled()
    return raw != "0"


def is_lk_pool_publish_age_enabled() -> bool:
    return bool(get_lk_moe_config().enabled and envs.LK_POOL_PUBLISH_AGE.get())


def is_lk_pool_lane_join_enabled() -> bool:
    return bool(get_lk_moe_config().enabled and envs.LK_POOL_LANE_JOIN.get())


def is_lk_pool_step_log_enabled() -> bool:
    return bool(get_lk_moe_config().enabled and envs.LK_POOL_STEP_LOG.get())


def lk_diag_dump_budget(budget: int) -> int:
    """Print budget for one per-step state dump: all of it, or none."""
    return budget if envs.LK_DIAG_DUMPS.get() else 0


def lk_route_probe_enabled() -> bool:
    config = get_lk_moe_config()
    return config.pool_enabled and config.route_probe


def is_lk_prefill_debug() -> bool:
    return envs.LK_PP_DEBUG.get()


def is_gpu_prefill_check() -> bool:
    """Whether to validate the arguments of every GPU-prefill call."""
    return envs.LK_GPU_PREFILL_CHECK.get()


def enabled_layerwise_load() -> bool:
    return envs.LK_MOE_LAYERWISE_LOAD.get()


def disable_lk_moe_gpu_prefill() -> int:
    """Temporarily force the GPU-prefill tier off; returns the old value."""
    global _gpu_prefill_min_tokens_override
    origin = get_gpu_prefill_min_tokens()
    _gpu_prefill_min_tokens_override = 0
    return origin


def enable_lk_moe_gpu_prefill(value: int) -> int:
    global _gpu_prefill_min_tokens_override
    _gpu_prefill_min_tokens_override = value
    return value


def reset_lk_moe_gpu_prefill_override() -> None:
    global _gpu_prefill_min_tokens_override
    _gpu_prefill_min_tokens_override = None


# A speculator head builds its draft inside this tag, and a dspark draft reuses
# the main numbering (model.layers.40+), so there its name alone reads "main".
_DRAFT_HEAD_MODEL_TAGS = {
    "dspark_head": "dspark",
    "dflash_head": "dspark",
    "eagle_head": "mtp",
    "lilicorr_head": "mtp",
}

# The first resolution happens at build time, where the head tag is live; the
# weight paths and pool registrations ask later, when only the name is left.
_resolved_model_types: dict[str, str] = {}


def get_model_type_from_layer_name(layer_name: str) -> str:
    lid = str(layer_name)
    known = _resolved_model_types.get(lid)
    if known is not None:
        return known
    if not lid:
        return "main"
    if lid.startswith("stages."):
        model_type = "dspark"
    elif lid.startswith("mtp.") or ".mtp." in lid:
        model_type = "mtp"
    else:
        from vllm.compilation import backends

        model_type = _DRAFT_HEAD_MODEL_TAGS.get(backends.model_tag, "main")
    _resolved_model_types[lid] = model_type
    return model_type


def is_lk_moe_mtp_layer(layer_name: str) -> bool:
    return get_model_type_from_layer_name(layer_name) == "mtp"


def extract_layer_index(layer_name: str, num_attn_module: int = 1) -> int:
    """Extract the layer index from a module name (vLLM-compatible)."""
    int_vals = [int(name) for name in layer_name.split(".") if name.isdecimal()]
    if not int_vals:
        raise ValueError(f"Cannot extract layer index from {layer_name!r}")
    if num_attn_module == 1 or "attn" not in layer_name:
        assert len(int_vals) == 1, (
            f"layer name {layer_name} should only contain one integer"
        )
        return int_vals[0]
    assert len(int_vals) <= 2, (
        f"layer name {layer_name} should contain at most two integers"
    )
    return int_vals[0] * num_attn_module + int_vals[1] if len(int_vals) == 2 else int_vals[0]


_role_table_warned: set[str] = set()


def _warn_role_table_ignored() -> None:
    """A recipe copied from SGLang can carry SPEC / MTP / DSPARK.  vLLM numbers
    layers continuously, so those per-role sets are written in a numbering scheme
    this process does not use; run over them once, out loud, rather than letting
    a line in a launch script look like it did something.
    """
    for field in (
        envs.LK_GPU_RESIDENT_MOE_LAYERS_SPEC,
        envs.LK_GPU_RESIDENT_MOE_LAYERS_MTP,
        envs.LK_GPU_RESIDENT_MOE_LAYERS_DSPARK,
    ):
        value = field.get()
        if value and field.name not in _role_table_warned:
            _role_table_warned.add(field.name)
            logger.warning(
                "%s=%r is ignored: vLLM numbers draft layers continuously after "
                "the main stack, so LK_GPU_RESIDENT_MOE_LAYERS already addresses "
                "them (name the draft by that id)",
                field.name,
                value,
            )


def parse_layer_set(layer_set: str | None) -> set[int] | None:
    if layer_set is None:
        return None
    layers: set[int] = set()
    for part in layer_set.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            try:
                start, end = int(start_text), int(end_text)
            except ValueError:
                continue
            if start <= end:
                layers.update(range(start, end + 1))
        else:
            try:
                layers.add(int(part))
            except ValueError:
                continue
    return layers


def is_lk_moe_gpu_resident_layer(
    layer_name: str | int, model_type: str | None = None
) -> bool:
    """Which layers keep their expert weights on the GPU, for ANY role.

    vLLM numbers layers CONTINUOUSLY -- the main stack is 0..num_hidden_layers-1
    and the draft comes after it (qwen38: main 0..47, draft = 48, which is why
    the boot log names it `mtp.layers.48.mlp.experts`).  So one table,
    LK_GPU_RESIDENT_MOE_LAYERS, already addresses draft layers exactly.  The
    per-role tables (SPEC / MTP / DSPARK) are sglang-side, where ids restart per
    role; consulting them here would shadow the continuous table with a set
    written in another numbering scheme.

    Two bugs this closes, both from answering before reading the table:
      * `if model_type != "main": return True` -- the draft was resident no
        matter what the recipe asked for.  Proof it was live: with LAYERS="" and
        SPEC="", resident("language_model.model.layers.48...") was False while
        resident("mtp.layers.48...") was True, and the boot logged the draft
        [GPU] against [CPU] for every main layer -- the draft's whole 512-expert
        MoE image sat on a 15.52 GiB card (residual 3.64 GiB) and the KV gate
        capped the mirror at 70,400 tokens against lsglang's 130,432.
      * resolving the per-role table for a draft (SPEC set-but-empty reads as
        "nothing resident", which is not what the caller's table said).

    SGLang's function of the same name reads one table and has no role special
    case; that is the behaviour mirrored here.
    """
    config = get_lk_moe_config()
    if not config.enabled:
        return True
    _warn_role_table_ignored()
    if isinstance(layer_name, str):
        layer_id = extract_layer_index(layer_name)
    else:
        layer_id = layer_name

    resident = parse_layer_set(config.gpu_resident_layers)
    return bool(resident and layer_id in resident)


def is_lk_moe_gpu_prefill_layer(layer_name: str) -> bool:
    # No model_type special case: the tier is a property of the TIER, not of the
    # role -- lk_moe separates roles with cfg.is_draft, so the draft is in too.
    return is_lk_gpu_prefill_enabled() and not is_lk_moe_gpu_resident_layer(layer_name)


def is_lk_moe_cpu_layer(layer_name: str) -> bool:
    if not is_lk_moe_feature_enabled():
        return False
    return (
        not is_lk_moe_gpu_resident_layer(layer_name)
        and not is_lk_moe_gpu_prefill_layer(layer_name)
    )


# --------------------------------------------------------------------------------
# Engram rows served from the checkpoint file (sglang parity)
#
# Both spellings of the cache budget count: whichever was set wins.
# --------------------------------------------------------------------------------


def is_lk_engram_nvme_enabled() -> bool:
    return envs.LK_ENGRAM_NVME.get()


def get_lk_engram_nvme_cache_bytes() -> int:
    if envs.LK_ENGRAM_NVME_CACHE_MB.is_set():
        return envs.LK_ENGRAM_NVME_CACHE_MB.get() << 20
    if envs.LK_NVME_CACHE_MB.is_set():
        return envs.LK_NVME_CACHE_MB.get() << 20
    return envs.LK_ENGRAM_NVME_CACHE_MB.get() << 20


def get_lk_engram_nvme_staging_bytes() -> int:
    return envs.LK_ENGRAM_NVME_STAGING_MB.get() << 20


def lk_nvme_direct() -> bool:
    # O_DIRECT without an NVMe arm to serve it would just cost double the faults.
    return is_lk_engram_nvme_enabled() and envs.LK_NVME_DIRECT.get()


def get_engram_gate_soft_us() -> int:
    return envs.LK_ENGRAM_GATE_SOFT_US.get()


# --------------------------------------------------------------------------------
# Pool membership registry (lk_moe 2.9.x byte budget)
#
# A cell's address is `base + pool_id * B`, so the id is a per-process census
# number keyed by layer NAME: role and registration order must not move it.
# --------------------------------------------------------------------------------

_pool_main_layers: list[str] = []
_pool_draft_layers: list[str] = []
_pool_ids: dict[str, int] = {}
_spec_draft_moe_layers: int = 0
_pool_registry_warned: list[bool] = [False]


_warned_once: set[str] = set()


def _warn_once(key: str, fmt: str, *args: Any) -> None:
    """Warn once per (site, argument set): a wiring gap that repeats on every
    layer must not repeat in the log either."""
    if key in _warned_once:
        return
    _warned_once.add(key)
    logger.warning(fmt, *args)


def is_main_layer(model_type: str) -> bool:
    return model_type == "main"


def is_draft_layer(model_type: str) -> bool:
    return model_type != "main"


def get_draft_pool_slots() -> int:
    value = envs.LK_POOL_DRAFT_SLOTS.get()
    if value <= 0:
        return get_pool_slots()
    return value


def regist_lk_pool_member(layer_name: str, model_type: str) -> None:
    """Claim the next census id for a layer that joins the pool. Idempotent."""
    lid = str(layer_name)
    if lid in _pool_ids:
        return
    _pool_ids[lid] = len(_pool_main_layers) + len(_pool_draft_layers)
    if get_pool_log() > 0:
        logger.info(
            "[pool] registry-add %s type=%s id=%d (main=%d draft=%d)",
            lid,
            model_type,
            _pool_ids[lid],
            len(_pool_main_layers),
            len(_pool_draft_layers),
        )
    (_pool_main_layers if is_main_layer(model_type) else _pool_draft_layers).append(
        lid
    )
    if is_draft_layer(model_type) and _spec_draft_moe_layers == 0:
        # The region is sized from the target model, before any draft layer
        # exists, so an undeclared draft books a cell that was never reserved.
        _warn_once(
            "draft-undeclared",
            "lk_moe pool: draft layer %r is joining the pool but no draft cells "
            "were declared (record_spec_draft_pool_cells found nothing); the "
            "region sized for the main stack alone will reject this claim",
            lid,
        )


def lk_pool_id(layer_name: str) -> int:
    """One counter across main and draft. -1 = not a member."""
    return _pool_ids.get(str(layer_name), -1)


def record_spec_draft_moe_layers(n: int) -> None:
    """Declare how many draft MoE layers will join the pool.

    The target model is loaded -- and so the region is sized -- before the draft
    exists, so the count has to be declared, not discovered.
    """
    global _spec_draft_moe_layers
    if get_pool_log() > 0:
        logger.info(
            "[pool] registry-spec record n=%d pid=%d (was %d)",
            int(n),
            os.getpid(),
            _spec_draft_moe_layers,
        )
    _spec_draft_moe_layers = max(_spec_draft_moe_layers, int(n))


def get_pool_member_layers() -> int:
    """Cells the region must hold. Draft layers may not have registered yet."""
    return len(_pool_main_layers) + max(
        len(_pool_draft_layers), _spec_draft_moe_layers
    )


def _draft_moe_layer_count(draft_model_config: Any) -> int:
    """How many MoE layers the draft builds (0 = nothing to declare).

    The field is spelled differently per model family and it is not always on
    the top-level config: a multimodal-style checkpoint keeps the text geometry
    (and with it the MTP block) under `text_config`, so reading `hf_config`
    alone reads "no draft layers" and books a region that is one cell short --
    which lk_moe then refuses at the draft's registration with
    "pool index N outside [0,N) of the counted members".
    """
    hf = getattr(draft_model_config, "hf_text_config", None)
    if hf is None:
        hf = getattr(draft_model_config, "hf_config", None)
    if hf is None:
        return 0

    def field(obj: Any, key: str) -> int:
        # A nested sub-config can arrive as an object or as a plain dict.
        value = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
        try:
            return int(value or 0)
        except (TypeError, ValueError):
            return 0

    mtp = getattr(hf, "mtp", None) if not isinstance(hf, dict) else hf.get("mtp")
    counts = []
    for obj in (hf, mtp):
        if obj is None:
            continue
        for key in ("num_nextn_predict_layers", "mtp_num_hidden_layers"):
            n = field(obj, key)
            if n > 0:
                counts.append(n)
        # A dspark draft builds one layer per target layer id it reads, and the
        # same checkpoint still carries the 1-layer MTP field it no longer uses.
        ids = (
            obj.get("dspark_target_layer_ids")
            if isinstance(obj, dict)
            else getattr(obj, "dspark_target_layer_ids", None)
        )
        if isinstance(ids, (list, tuple)):
            counts.append(len(ids))
    if counts:
        return max(counts)
    # Some configs carry the MTP geometry as its own sub-config, where the
    # stack's depth is just that config's num_hidden_layers.
    return field(mtp, "num_hidden_layers") if mtp is not None else 0


def record_spec_draft_pool_cells(
    speculative_config: Any, num_main_layers: int
) -> None:
    """Declare the draft MoE layers that will join the pool, before the region
    is sized (the target model is loaded, and so books the region, first).

    Only the layers that actually JOIN are counted: a resident draft layer is
    never registered, and reserving a cell for it would burn B bytes for the life
    of the process.  vLLM numbers the draft continuously after the main stack, so
    the residency table is consulted with the ids the draft will really use --
    qwen38's draft is layer 48, not layer 0.
    """
    if speculative_config is None or not is_lk_pool_enabled():
        return
    draft_model_config = getattr(speculative_config, "draft_model_config", None)
    if draft_model_config is None:
        return
    n = _draft_moe_layer_count(draft_model_config)
    if n <= 0:
        # A draft that reports no layers books a one-cell-short region and the
        # failure lands later as a bare region throw; name the config read.
        if getattr(speculative_config, "method", "") in (
            "mtp",
            "eagle",
            "eagle3",
            "nextn",
            "dflash",
            "dspark",
        ):
            _warn_once(
                "draft-count-missing",
                "lk_moe pool: speculative method=%s but no draft MoE layer count "
                "was found on %s (looked for num_nextn_predict_layers / "
                "mtp_num_hidden_layers on hf_text_config and its mtp block); the "
                "region is being sized without the draft",
                speculative_config.method,
                type(draft_model_config.hf_config).__name__,
            )
        return
    record_spec_draft_moe_layers(
        sum(
            1
            for i in range(n)
            if not is_lk_moe_gpu_resident_layer(int(num_main_layers) + i)
        )
    )


def is_lk_pool_layer(layer_name: str, model_type: str | None = None) -> bool:
    # Registry membership is the answer, and it is the same call on both stacks:
    # a draft is a member too, told apart by cfg.is_draft, not by exclusion.
    return str(layer_name) in _pool_ids


def fill_lk_moe_config(
    cfg: Any,
    layer_name: str | None = None,
    weight_format: str | None = None,
) -> Any:
    """Apply the centralized env snapshot to an ``lk_moe.MOEConfigV2``.

    This is the one integration point between vLLM and the lk_moe env surface;
    field names mirror lk_moe 2.9.x and SGLang's ``_fill_lk_cfg``.  Geometry
    (hidden_size / expert_num / top_k / max_batch_size) is the caller's, and it
    must already be set: the flashinfer reservation below reads it back.

    ``weight_format`` is this layer's expert-weight format (``nvfp4`` /
    ``mxfp4`` / ``fp8`` / ``bf16``), known at each call site because each one is
    a weight-format path.  It carries two decisions: the W4A4 bit, and the fact
    that a 16-bit expert set has no whole-window kernel and rides cutlass.

    The pool cell count comes from the membership registry, not from a caller's
    count: cells are claimed one layer at a time and a draft counts exactly like
    a main layer (one more B), which a main-layer loop cannot see.
    """
    config = get_lk_moe_config()
    if layer_name is not None:
        model_type = get_model_type_from_layer_name(layer_name)
        is_resident = is_lk_moe_gpu_resident_layer(layer_name, model_type)
        is_prefill = is_lk_moe_gpu_prefill_layer(layer_name)
        is_pool = is_lk_pool_layer(layer_name, model_type)
        try:
            cfg.layer_id = extract_layer_index(layer_name)
        except (ValueError, AssertionError):
            cfg.layer_id = 0
        cfg.pool_cache = bool(is_pool)
        cfg.gpu_prefill_engine = (
            config.prefill_engine_choice
            if (is_prefill and not is_resident)
            else ""
        )
        if (
            cfg.gpu_prefill_engine not in ("", "cutlass")
            and weight_format in ("bf16", "fp16")
        ):
            logger.info(
                "layer %s: 16-bit experts, GPU prefill rides cutlass (the recipe "
                "asked for %s, which has no kernel for this format)",
                layer_name,
                cfg.gpu_prefill_engine,
            )
            cfg.gpu_prefill_engine = "cutlass"
        cfg.is_draft = is_draft_layer(model_type)
        cfg.pool_decode = bool(is_lk_pool_decode_enabled() and is_pool)
        cfg.pool_layer_id = lk_pool_id(layer_name)
        if cfg.pool_layer_id < 0 and is_lk_pool_enabled() and not is_resident:
            # Not a member is a wiring bug: say it once, with both sides.
            if not _pool_registry_warned[0]:
                _pool_registry_warned[0] = True
                logger.warning(
                    "lk_moe pool: registry has NO entry for layer_name=%r "
                    "(layer_id=%s); this layer runs pool-OFF",
                    layer_name,
                    cfg.layer_id,
                )
        if cfg.is_draft:
            cfg.pool_slot_cap = get_draft_pool_slots()
    cfg.pool_member_layers = get_pool_member_layers()
    cfg.pool_slots = config.pool_slots
    cfg.pool_window = config.pool_window
    cfg.pool_inflight = config.pool_inflight
    cfg.pool_log = config.pool_log
    cfg.verify_resident = config.verify_resident
    cfg.verify_pump = config.verify_pump
    cfg.hf_mbox = config.hf_mbox
    cfg.prefill_min_tokens = config.prefill_min_tokens
    cfg.prefill_d_slots = config.prefill_d_slots
    cfg.prefill_wave_experts = config.prefill_wave_experts
    cfg.prefill_dbg = config.prefill_debug
    cfg.route_probe = lk_route_probe_enabled()
    if weight_format is not None:
        # One knob, one bit. Resolved here through the validity table, so the bit
        # reaches lk_moe stricter than the bare knob SGLang can pass.
        cfg.prefill_w4a4 = (
            1
            if resolve_layer_prefill_quant(
                weight_format,
                cfg.gpu_prefill_engine or config.prefill_engine_choice,
            )
            == "w4a4"
            else 0
        )
        # flashinfer's static demand must be on cfg before the first ctor books
        # the region; a draft never books it, so it never needs the mirror.
        if (
            cfg.gpu_prefill_engine == "flashinfer"
            and weight_format in ("nvfp4", "mxfp4")
            and not cfg.is_draft
        ):
            from lk_moe.prefill_flashinfer import fi_reserve_bytes

            cfg.fi_mirror_bytes, cfg.fi_ws_bytes = fi_reserve_bytes(
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.expert_num,
                cfg.top_k,
                cfg.max_batch_size,
                bool(cfg.prefill_w4a4),
            )
    return cfg
