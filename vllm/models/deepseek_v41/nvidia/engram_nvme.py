# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram rows served from the checkpoint shard by the lk_moe N1 filler.

The table is never materialized: a lookup kernel publishes the ids this rank
owns into a pinned ring and bumps a counter, the filler thread drains, sort and
run-merges them and preads the rows into pinned stage slots, and a merge kernel
reads the staged bytes over PCIe and dequantizes them. Nothing here touches
CUDA from the host side, so graph capture and replay stay exact, and no copy of
the table exists in RAM at any point.

The caller's shard in global table rows is the only split rule. Ids stay global
the way the layer keeps them and are rebased in the kernels, while the
checkpoint offsets point at global row 0 and are rebased here, once.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.fp8_emulate import (
    e4m3fn_u8_to_f32,
    fp8_native_supported,
)
from vllm.utils.lk_moe_env import (
    get_engram_gate_soft_us,
    get_lk_engram_nvme_cache_bytes,
    get_lk_engram_nvme_staging_bytes,
    is_lk_engram_nvme_enabled,
    lk_nvme_direct,
)

logger = init_logger(__name__)

# e8m0 has no zero: the exponent byte 0 encodes 2**-127.
_E8M0_ZERO = 2.0**-127
# The ring bounds the in-flight depth: a wrap over an unserved id trips the
# gate instead of dropping the row, so gathers walk in half-ring chunks.
_RING = 1 << 16
_RING_MASK = _RING - 1
_CHUNK = _RING // 2
_GATE_SOFT_US = get_engram_gate_soft_us()


def checkpoint_table(
    model_path: str | os.PathLike, layer_id: int, rows: int, dim: int, block: int
) -> tuple[Path, tuple[int, int]]:
    """Return the validated shard and the byte offsets of its two tensors.

    The filler reads one contiguous run of weight rows and one of scale blocks,
    so the pair must share a shard with neither extent reaching into the other.
    """
    if dim != 256 or rows < 1:
        raise ValueError("NVMe Engram requires nonempty 256-wide FP8 tables")
    if block != 32:
        raise ValueError("NVMe Engram serves 32-column FP8 blocks")
    root = Path(model_path).resolve()
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        raise ValueError("NVMe Engram requires a local indexed safetensors checkpoint")
    index = json.loads(index_path.read_text())["weight_map"]
    prefix = f"layers.{layer_id}.engram.embed."
    names = [prefix + "weight", prefix + "scale"]
    if any(name not in index for name in names):
        raise ValueError(f"Missing Engram checkpoint entries for layer {layer_id}")
    if index[names[0]] != index[names[1]]:
        raise ValueError("NVMe Engram weight and scale must share a checkpoint shard")
    shard = (root / index[names[0]]).resolve()
    if not shard.is_relative_to(root):
        raise ValueError("Engram shard must be inside the checkpoint directory")
    with shard.open("rb") as source:
        size = os.fstat(source.fileno()).st_size
        header, data_base = _header(source, size)
    offsets, extents = [], []
    for name, dtype, width in zip(names, ("F8_E4M3", "F8_E8M0"), (256, 8)):
        tensor = header.get(name, {})
        span = tensor.get("data_offsets", [])
        if (
            tensor.get("dtype") != dtype
            or tensor.get("shape") != [rows, width]
            or len(span) != 2
            or any(type(value) is not int for value in span)
            or not 0 <= span[0] <= span[1] <= size - data_base
            or span[1] - span[0] != rows * width
        ):
            raise ValueError(f"Invalid Engram tensor metadata: {name}")
        extents.append(span)
        offsets.append(data_base + span[0])
    if max(span[0] for span in extents) < min(span[1] for span in extents):
        raise ValueError("Overlapping Engram weight and scale extents")
    return shard, (offsets[0], offsets[1])


def _header(source, size: int) -> tuple[dict, int]:
    """The tensor table and the absolute offset of the data section."""
    raw = source.read(8)
    if len(raw) != 8:
        raise ValueError("Truncated safetensors header")
    length = struct.unpack("<Q", raw)[0]
    if not 2 <= length <= min(100_000_000, size - 8):
        raise ValueError("Invalid safetensors header length")
    return json.loads(source.read(length)), 8 + length


def validate_configuration(*, pp_size: int) -> None:
    """The platform facts a row source needs; the arms are the caller's."""
    if sys.platform != "linux" or torch.version.cuda is None:
        raise ValueError("NVMe Engram requires Linux and CUDA")
    if pp_size != 1:
        raise ValueError("NVMe Engram requires pipeline parallelism = 1")


@triton.jit
def _nvme_lookup(
    ids_ptr,
    d_tk_ptr,
    h_ring_ptr,
    h_cnt_ptr,
    stat_ptr,
    row_lo,
    row_hi,
    ring_mask,
):
    r = tl.program_id(0)
    id = tl.load(ids_ptr + r)
    h_cnt = h_cnt_ptr.to(tl.pointer_type(tl.int64))
    h_ring = h_ring_ptr.to(tl.pointer_type(tl.int64))
    tl.atomic_add(stat_ptr, 1)
    if (id >= row_lo) & (id < row_hi):
        # The ring carries shard-local ids: that is the only rebasing the
        # filler's offset arithmetic ever sees.
        pos = tl.atomic_add(h_cnt, 1)
        tl.store(h_ring + (pos & ring_mask), id - row_lo)
        tl.store(d_tk_ptr + (r & 65535), pos)
    else:
        tl.store(d_tk_ptr + (r & 65535), 0)
        tl.atomic_add(stat_ptr + 2, 1)


@triton.jit
def _nvme_merge(
    ids_ptr,
    out_ptr,
    d_tk_ptr,
    h_stamp_ptr,
    h_stage_ptr,
    stat_ptr,
    row_lo,
    row_hi,
    stage_mask,
    DIM: tl.constexpr,
    BLK: tl.constexpr,
    E8M0_ZERO: tl.constexpr,
    FP8_PTR: tl.constexpr,
):
    r = tl.program_id(0)
    id = tl.load(ids_ptr + r)
    owned = (id >= row_lo) & (id < row_hi)
    tk = tl.load(d_tk_ptr + (r & 65535))
    slot = tk & stage_mask
    # The filler stamps ticket+1 once a row lands, so any other value means it
    # never did: emit ZERO, never the slot's stale bytes, and count it for _tick.
    stamp_ok = tl.load(h_stamp_ptr.to(tl.pointer_type(tl.int64)) + slot) == tk + 1
    if owned:
        if not stamp_ok:
            tl.atomic_add(stat_ptr + 1, 1)
    base = h_stage_ptr.to(tl.int64) + slot.to(tl.int64) * (DIM + DIM // BLK)
    offs = tl.arange(0, DIM)
    if FP8_PTR:
        vals = tl.load(
            base.to(tl.pointer_type(tl.float8e4nv)) + offs, mask=owned, other=0.0
        ).to(tl.float32)
    else:
        byte = tl.load(base.to(tl.pointer_type(tl.uint8)) + offs, mask=owned, other=0)
        vals = e4m3fn_u8_to_f32(byte)
    exps = tl.load(
        (base + DIM).to(tl.pointer_type(tl.uint8)) + offs // BLK, mask=owned, other=0
    ).to(tl.int32)
    scale = (exps << 23).to(tl.float32, bitcast=True)
    scale = tl.where(exps == 0, E8M0_ZERO, scale)
    out = tl.where(owned & stamp_ok, vals * scale, 0.0)
    tl.store(out_ptr + r * DIM + offs, out.to(tl.bfloat16))


class NvmeEngramStore:
    """One Engram layer's rows, served by one filler slot.

    ``row_start`` and ``shard_rows`` are the caller's shard in global table rows;
    ids stay global and ``row_lo`` is what the kernels subtract, so the filler,
    the kernels and the layer agree on which rows this rank serves.
    """

    def __init__(
        self,
        model_path: str | os.PathLike,
        layer_id: int,
        rows: int,
        dim: int,
        block: int,
        cache_bytes: int,
        staging_bytes: int,
        *,
        row_start: int,
        shard_rows: int,
    ) -> None:
        import lk_moe

        if not 0 <= row_start <= row_start + shard_rows <= rows:
            raise ValueError(
                f"Engram shard [{row_start}, {row_start + shard_rows}) is not "
                f"inside the table of {rows} rows"
            )
        row_bytes = dim + dim // block
        stage_rows = _RING
        while stage_rows * row_bytes < staging_bytes and stage_rows < 1 << 24:
            stage_rows *= 2
        self.rows = rows
        self.dim = dim
        self.block = block
        self.row_start = row_start
        self.row_hi = shard_rows
        self._layer = layer_id
        self._stage_rows = stage_rows
        self._cache_bytes = int(cache_bytes)
        self._warns = 0
        self._faults = 0
        self._loaded: set[str] = set()
        shard, (w_off, s_off) = checkpoint_table(model_path, layer_id, rows, dim, block)
        w_off += row_start * dim
        s_off += row_start * (dim // block)
        device = torch.device("cuda")
        self._h_ring = torch.full(
            (_RING,), -1, dtype=torch.int64, device="cpu"
        ).pin_memory()
        self._h_cnt = torch.zeros(2, dtype=torch.int64, device="cpu").pin_memory()
        self._h_stamp = torch.zeros(
            stage_rows, dtype=torch.int64, device="cpu"
        ).pin_memory()
        self._h_stage = torch.zeros(
            (stage_rows, row_bytes), dtype=torch.uint8, device="cpu"
        ).pin_memory()
        self._d_tk = torch.zeros(_RING, dtype=torch.int64, device=device)
        self._err = torch.zeros(1, dtype=torch.int64, device=device)
        self._stat = torch.zeros(3, dtype=torch.int64, device=device)
        self._pin = torch.zeros(3, dtype=torch.int64, device="cpu").pin_memory()
        self._calls = 0
        fd = os.open(str(shard), os.O_RDONLY)
        direct_fd = 0
        if lk_nvme_direct():
            direct_fd = os.open(str(shard), os.O_RDONLY | os.O_DIRECT)
        self._slot = lk_moe.nvme_filler_attach_gather(
            fd,
            w_off,
            s_off,
            dim,
            dim // block,
            self.row_hi,
            _RING_MASK,
            self._h_ring.data_ptr(),
            self._h_cnt.data_ptr(),
            [self._h_stage.data_ptr()],
            stage_rows,
            self._h_stamp.data_ptr(),
            direct_fd,
            self._cache_bytes or get_lk_engram_nvme_cache_bytes(),
        )
        if self._slot < 0:
            os.close(fd)
            raise RuntimeError(
                f"NVMe Engram filler attach failed for layer {layer_id}"
            )
        # The worker preads through this descriptor for the process lifetime and
        # captured graphs reference the pinned buffers: neither is released.
        self._fd = fd
        _register(self)

    def validate_weight(self, kind: str, source: torch.Tensor) -> None:
        if kind in self._loaded:
            raise RuntimeError("NVMe Engram checkpoints are immutable; restart to reload")
        width, dtype = (
            (256, torch.float8_e4m3fn)
            if kind == "weight"
            else (8, torch.float8_e8m0fnu)
        )
        if list(source.shape) != [self.rows, width] or source.dtype != dtype:
            raise ValueError(f"Engram {kind} checkpoint shape/dtype mismatch")
        self._loaded.add(kind)

    def finish_load(self) -> None:
        # Nothing delivered is the point; a partial delivery means the loader
        # filled only one of the two tensors, which no arm of ours can serve.
        if self._loaded and self._loaded != {"weight", "scale"}:
            raise ValueError(
                "NVMe Engram checkpoint did not load both weight and scale"
            )

    def stats(self) -> dict:
        import lk_moe

        out = dict(lk_moe.nvme_filler_stats(self._slot))
        self._pin.copy_(self._stat, non_blocking=True)
        torch.cuda.synchronize()
        look, bad, bad_id = (int(value) for value in self._pin.tolist())
        out["lookups"] = look
        out["bad"] = bad
        out["bad_ids"] = bad_id
        return out

    def lookup(self, ids: torch.Tensor, out: torch.Tensor) -> None:
        """Gather global ids into ``out`` as BF16 rows of ``dim``."""
        import lk_moe

        count = ids.numel()
        if not count:
            return
        if ids.dtype != torch.int64 or not ids.is_cuda:
            raise ValueError("Engram ids must be int64 CUDA ids")
        if out.dtype != torch.bfloat16 or not out.is_cuda:
            raise ValueError("NVMe Engram serves BF16 rows")
        if out.shape[-1] != self.dim or out.numel() != count * self.dim:
            raise ValueError(
                f"NVMe Engram output must be {count} rows of {self.dim}"
            )
        stream = torch.cuda.current_stream().cuda_stream
        flat = ids.reshape(-1)
        rows = out.view(-1, self.dim)
        for off in range(0, count, _CHUNK):
            n = min(_CHUNK, count - off)
            _nvme_lookup[(n,)](
                flat[off:],
                self._d_tk,
                self._h_ring.data_ptr(),
                self._h_cnt.data_ptr(),
                self._stat,
                self.row_start,
                self.row_hi,
                _RING_MASK,
                num_warps=1,
            )
            # The gate waits for the filler to serve what the lookup published;
            # past the soft limit it flags err and keeps waiting.
            lk_moe.nvme_gate(
                self._h_cnt.data_ptr(),
                self._err.data_ptr(),
                _GATE_SOFT_US,
                stream,
                0,
            )
            _nvme_merge[(n,)](
                flat[off:],
                rows[off:],
                self._d_tk,
                self._h_stamp.data_ptr(),
                self._h_stage.data_ptr(),
                self._stat,
                self.row_start,
                self.row_hi,
                self._stage_rows - 1,
                DIM=self.dim,
                BLK=self.block,
                E8M0_ZERO=_E8M0_ZERO,
                FP8_PTR=fp8_native_supported(),
            )
        self._tick()

    def _tick(self) -> None:
        import lk_moe

        self._calls += 1
        if self._calls % 64 or torch.cuda.is_current_stream_capturing():
            return
        # The copy is stream-ordered: without the sync the pinned side still
        # holds the previous window, so a fault would be reported as a clean one.
        self._pin.copy_(self._stat, non_blocking=True)
        torch.cuda.synchronize()
        look, bad, bad_id = (int(value) for value in self._pin.tolist())
        # A soft-limit trip is sticky on device: read it, tally it, re-arm. It
        # is survivable, because the wait continued and the rows landed.
        warn = int(self._err.sum().item())
        if warn:
            self._warns += 1
            logger.warning(
                "[engram-nvme] layer %d gate waited past %d us (warns=%d): "
                "disk slower than the pipeline",
                self._layer,
                _GATE_SOFT_US,
                self._warns,
            )
            self._err.zero_()
        # Graph replay never reaches this python path, so the line counts the
        # eager (prefill-side) lookups only.
        filler = lk_moe.nvme_filler_stats(self._slot)
        logger.info(
            "[engram-nvme] layer-lookups=%d bad=%d bad_ids=%d warns=%d "
            "filler(cycles=%d rows=%d preads=%d dedup=%d hits=%d MB=%d)",
            look,
            bad,
            bad_id,
            self._warns,
            filler["cycles"],
            filler["rows"],
            filler["preads"],
            filler["dedup"],
            filler["hits"],
            filler["bytes"] >> 20,
        )
        self._stat.zero_()
        if bad or bad_id:
            self._faults += bad + bad_id
            raise RuntimeError(
                f"NVMe Engram gather fault: bad={bad} bad_ids={bad_id} "
                f"gate_err={warn}"
            )


_INSTANCES: list[NvmeEngramStore] = []


def _register(store: NvmeEngramStore) -> None:
    _INSTANCES.append(store)


def shutdown() -> None:
    """Tear down every filler worker (process exit; captured graphs gone)."""
    import lk_moe

    lk_moe.nvme_filler_detach_all()
    _INSTANCES.clear()


def enabled_store(
    model_path: str | os.PathLike,
    layer_id: int,
    rows: int,
    dim: int,
    block: int,
    *,
    row_start: int,
    shard_rows: int,
    cache_shares: int,
) -> NvmeEngramStore:
    """Build the store the knob asks for, sharing one budget across the ranks.

    ``cache_shares`` is how many stores the machine holds: the knob is a
    whole-machine budget, so reading it per store would ask for it that many
    times over.
    """
    if not is_lk_engram_nvme_enabled():
        raise RuntimeError("NVMe Engram store built while the knob is off")
    return NvmeEngramStore(
        model_path,
        layer_id,
        rows,
        dim,
        block,
        max(1 << 26, get_lk_engram_nvme_cache_bytes() // max(1, cache_shares)),
        get_lk_engram_nvme_staging_bytes(),
        row_start=row_start,
        shard_rows=shard_rows,
    )
