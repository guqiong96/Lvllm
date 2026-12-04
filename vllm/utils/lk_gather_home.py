# SPDX-License-Identifier: Apache-2.0
"""A token-axis all-gather that writes into the stream buffer the caller owns.

``ColumnParallelLinear(gather_output=True)`` allocates the gathered output on
every forward, so the device peak follows the row count. At the one forward
width this draft's HC projection gathers 32768 x 4 x 2560 bf16 = 640 MiB, and
NCCL's per-rank copies plus the concatenation make the step cost 1600 MiB
(measured, TP2 5060 Ti). That is what a long prefill runs out of: a field OOM
asked for 626.00 MiB against 475.44 MiB free, naming this line.

Reserving a second buffer of that geometry is not the fix: on the 164k tier it
would cost 0.81 GiB of the 2.75 GiB KV pool and the engine would refuse to boot
at 164k (measured -- estimated max length 102400). The draft already owns an
hc-wide token-axis buffer at exactly this width, and it is dead from the moment
the pre-FC norm has read it. So the gather writes there.

The wire layout is rank-major and a stream buffer's is row-major, so data moves
in through a small staging buffer, row chunk by row chunk: one gather, one
strided copy, nothing allocated.
"""

from __future__ import annotations

import math

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.utils.lk_moe_env import get_forward_token_width

logger = init_logger(__name__)

# Rows per gather step. The gather is wire-bound, not launch-bound: 128 to 32768
# rows all take ~45 ms at the one width on a TP2 5060 Ti pair, so staging small.
STAGING_ROWS = 256


class GatherHome:
    """The staging and the index math of one token-axis gather.

    ``out_shape`` is the gathered (unsharded) shape below the token axis:
    ``(hidden,)`` for a plain projection, ``(hc_count, hidden)`` for the HC
    stream, whose feature axis is the concatenation of the TP shards.
    ``shard_cols`` is that layer's own sharded output width, so the feature axis
    is split by the same expression the linear used, not by a second one.

    The destination comes from the caller, so the only bytes reserved here are
    the staging the copy loops through.
    """

    def __init__(
        self,
        name: str,
        out_shape: tuple[int, ...],
        shard_cols: int,
        inner_tokens: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        from vllm.distributed import get_tensor_model_parallel_world_size

        self.name = name
        self.out_shape = tuple(out_shape)
        self.mid_shape = self.out_shape[:-1]
        self.tp = get_tensor_model_parallel_world_size()
        self.width = get_forward_token_width(inner_tokens)
        if shard_cols <= 0 or shard_cols * self.tp != self.out_shape[-1]:
            raise RuntimeError(
                f"{name}: a shard of {shard_cols} columns cannot build a "
                f"{self.out_shape[-1]}-column gathered axis over {self.tp} ranks"
            )
        self.col = shard_cols
        self.shard_shape = (*self.mid_shape, shard_cols)
        self.local = math.prod(self.shard_shape)
        self.staging_rows = min(STAGING_ROWS, self.width)
        if self.tp == 1:
            self.staging = None
            self.group = None
            return
        self.staging = torch.empty(
            self.tp * self.staging_rows * self.local, dtype=dtype, device=device
        )
        from vllm.distributed import get_tp_group

        self.group = get_tp_group().device_group
        from vllm.utils import vram_ledger

        vram_ledger.declare(f"{name} gather staging", self.staging)
        logger.info(
            "%s: token-axis gather writes into the caller's stream buffer; "
            "staging %.1f MiB, %d rows per gather step.",
            name,
            self.staging.numel() * self.staging.element_size() / 2**20,
            self.staging_rows,
        )

    def gather(self, stream: torch.Tensor, shard: torch.Tensor) -> torch.Tensor:
        """Lay ``shard`` (this rank's columns of the forward's rows) side by side
        in ``stream`` (the caller's rows of the gathered stream) and return it.

        ``stream`` is a destination, not a source: the GEMM that read it and
        produced ``shard`` is finished before the first copy runs.
        """
        if self.tp == 1:
            return shard

        rows = shard.shape[0]
        if rows > self.width:
            raise RuntimeError(
                f"{self.name}: {rows} rows exceeds the {self.width}-row forward "
                f"width; the scheduler and get_forward_token_width() no longer "
                f"agree"
            )
        if tuple(stream.shape) != (rows, *self.out_shape):
            raise RuntimeError(
                f"{self.name}: the stream destination is {tuple(stream.shape)}, "
                f"expected (rows, {' x '.join(str(s) for s in self.out_shape)}) "
                f"for {rows} rows"
            )
        if tuple(shard.shape[1:]) != self.shard_shape:
            raise RuntimeError(
                f"{self.name}: expected shard shape (token, "
                f"{' x '.join(str(s) for s in self.shard_shape)}), got "
                f"{tuple(shard.shape)}"
            )
        for label, tensor in (("stream", stream), ("shard", shard)):
            if not tensor.is_contiguous():
                raise RuntimeError(
                    f"{self.name}: the {label} is not contiguous, so the copy "
                    f"would need a temporary of it"
                )
            if tensor.dtype is not self.staging.dtype:
                raise RuntimeError(
                    f"{self.name}: the {label} is {tensor.dtype}, the gather is "
                    f"{self.staging.dtype}: that would convert, not gather"
                )

        # stream: (token, mid..., tp, col) <- wire: (tp, token, mid..., col)
        tail = len(self.mid_shape) + 2
        permute = (1, *range(2, tail), 0, tail)
        for lo in range(0, rows, self.staging_rows):
            n = min(self.staging_rows, rows - lo)
            stage = self.staging[: self.tp * n * self.local]
            dist.all_gather_into_tensor(stage, shard[lo : lo + n], group=self.group)
            stream[lo : lo + n].view(n, *self.mid_shape, self.tp, self.col).copy_(
                stage.view(self.tp, n, *self.shard_shape).permute(permute)
            )
        return stream


def unhomed_gathers(root: object) -> list[str]:
    """The column-parallel linears under ``root`` that still gather their output
    into a fresh allocation, by name.

    A homeless gather is invisible until it OOMs, so a model that runs one at
    token width says so here and its init turns a non-empty list into a boot
    error.
    """
    from vllm.model_executor.layers.linear import ColumnParallelLinear

    return [
        name or type(module).__name__
        for name, module in root.named_modules()  # type: ignore[attr-defined]
        if isinstance(module, ColumnParallelLinear) and module.gather_output
    ]
