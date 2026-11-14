# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-resident Qwen4Exp position-learning enhancement layers."""

import os
from collections.abc import Sequence
from dataclasses import replace

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CacheConfig, ModelConfig, VllmConfig, get_current_vllm_config
from vllm.forward_context import (
    get_forward_context,
    override_forward_context,
    slice_forward_context,
)
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.layers.mamba.abstract import (
    MambaBase,
    get_mamba_prefill_checkpoint_alignment,
    get_mamba_prefill_checkpoint_grid,
)
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointExporter,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_shard
from vllm.utils.lk_moe_env import get_super_chunk_size
from vllm.utils import vram_ledger
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionBackend,
    PleShortConvAttentionMetadata,
)
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

from ..common.ops.ple import ple_conv, ple_gate
from .ngram_embedding import Qwen4ExpNGramEmbedding


class Qwen4ExpPLEGroupedNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float,
        group_size: int | None,
        dtype: torch.dtype | None,
    ) -> None:
        super().__init__()
        if group_size is not None and hidden_size % group_size:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by "
                f"group_size ({group_size})"
            )
        self.eps = eps
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        if self.group_size is None:
            variance = hidden_states.square().mean(dim=-1, keepdim=True)
            normalized = hidden_states * torch.rsqrt(variance + self.eps)
        else:
            grouped = hidden_states.unflatten(
                -1, (hidden_states.shape[-1] // self.group_size, self.group_size)
            )
            variance = grouped.square().mean(dim=-1, keepdim=True)
            normalized = (grouped * torch.rsqrt(variance + self.eps)).flatten(-2)
        return (normalized * (1.0 + self.weight.float())).to(input_dtype)


class Qwen4ExpPLELayer(nn.Module, MambaBase):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        vllm_config: VllmConfig,
        layer_idx: int = 0,
        ple_dense_layer_id: int | None = None,
        prefix: str = "",
        use_sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        self.use_sequence_parallel = use_sequence_parallel
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.model_config: ModelConfig = model_config
        self.cache_config: CacheConfig = cache_config
        self.layer_idx = layer_idx
        self.ple_dense_layer_id = (
            int(ple_dense_layer_id)
            if ple_dense_layer_id is not None
            else int(layer_idx)
        )
        self.prefix = prefix
        self.hidden_size = int(config.hidden_size)
        self.hc_count = config.hc_count
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.conv_kernel_size = int(config.ple_conv_kernel_size)
        self.short_conv_dilation = int(config.ngram_size)
        self.conv_state_len = (self.conv_kernel_size - 1) * self.short_conv_dilation
        # The conv window ending at a checkpoint is a copy of its last inputs.
        self._checkpoint_exporter = MambaPrefillCheckpointExporter(
            state_len=self.conv_state_len
        )
        self.num_spec_tokens = vllm_config.num_speculative_tokens
        # Row block for the PLE gate pipeline (see forward): the inner chunk,
        # not the super-chunk CAP.
        self._ple_gate_block_rows = int(
            vllm_config.scheduler_config.max_num_batched_tokens
        )
        self.activation = "silu"
        self.ple_embedding = Qwen4ExpNGramEmbedding(
            config,
            int(config.ple_embed_dim),
            self.ple_dense_layer_id,
            # The pinned ngram-prefetch staging holds one row per token of
            # the largest scheduled step; a super-chunk forward raises that
            # from max_num_batched_tokens to the CAP (LK_GPU_PREFILL_SUB_M).
            max(
                vllm_config.scheduler_config.max_num_batched_tokens,
                get_super_chunk_size(),
            ),
            data_parallel_rank=vllm_config.parallel_config.data_parallel_rank,
            prefix=f"{prefix}.ple_embedding",
            quant_config=quant_config,
            params_dtype=model_config.dtype,
            use_sequence_parallel=self.use_sequence_parallel,
        )
        # Projection weights stay replicated even when their token rows are sharded.
        self.kv_proj = MergedColumnParallelLinear(
            int(config.ple_embed_dim),
            [self.hc_hidden_size, self.hidden_size],
            bias=False,
            params_dtype=model_config.dtype,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_proj",
            disable_tp=True,
        )
        norm_args = (
            self.hc_hidden_size,
            config.rms_norm_eps,
            self.hidden_size,
            model_config.dtype,
        )
        self.norm_key = Qwen4ExpPLEGroupedNorm(*norm_args)
        self.norm_query = Qwen4ExpPLEGroupedNorm(*norm_args)
        self.norm_conv = Qwen4ExpPLEGroupedNorm(*norm_args)
        self.conv1d = nn.Conv1d(
            self.hc_hidden_size,
            self.hc_hidden_size,
            self.conv_kernel_size,
            groups=self.hc_hidden_size,
            padding=self.conv_state_len,
            dilation=self.short_conv_dilation,
            bias=False,
            dtype=model_config.dtype,
        )
        nn.init.zeros_(self.conv1d.weight)
        self.conv1d.weight._no_reinit = True
        self.kv_cache = (torch.tensor([]),)
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def _dequantize_embeddings(
        self,
        embeddings: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Dequantize PLE lookup output."""
        return self.ple_embedding.ngram_embedding.dequantize(
            embeddings,
            output_dtype,
        )

    def start_prefetch(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> None:
        """Start the pinned PLE lookup while the preceding decoder layer runs."""
        self.ple_embedding.start_prefetch(input_ids, query_start_loc, ngram_context)

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.SHORT_CONV

    @property
    def is_kv_cache_tp_replicated(self) -> bool:
        return True

    def get_attn_backend(self) -> type[PleShortConvAttentionBackend]:
        return PleShortConvAttentionBackend

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            self.model_config.dtype, self.cache_config.mamba_cache_dtype
        )

    def get_state_shape(self) -> Sequence[tuple[int, ...]]:
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=self.hc_hidden_size,
            conv_kernel=self.conv_state_len + 1,
            num_spec=self.num_spec_tokens,
        )

    def get_prefill_checkpoint_alignment(self) -> int | None:
        return 1 if self.cache_config.mamba_cache_mode == "align" else None

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
        spec = super().get_kv_cache_spec(vllm_config)
        # The scheduler takes internal checkpoints only when every Mamba layer
        # can export them.
        if (
            self.get_prefill_checkpoint_alignment() is None
            or get_mamba_prefill_checkpoint_alignment(vllm_config) is None
            or not isinstance(spec, MambaSpec)
        ):
            return spec
        grid = get_mamba_prefill_checkpoint_grid(vllm_config)
        # Offsets are multiples of the grid, so the window holds only inputs.
        assert grid >= self.conv_state_len
        return replace(
            spec, num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=grid
        )

    def _short_conv_dilated_dispatch(
        self,
        inputs: torch.Tensor,
        residual: torch.Tensor,
        outer_residual: torch.Tensor | None,
        metadata: PleShortConvAttentionMetadata,
        conv_state: torch.Tensor,
        conv_weights: torch.Tensor,
    ) -> None:
        num_prefills = metadata.num_prefills
        num_decodes = metadata.num_decodes
        num_decode_tokens = metadata.num_decode_tokens
        num_prefill_tokens = metadata.num_prefill_tokens
        has_prefill = num_prefills > 0
        has_decode = num_decodes > 0
        has_spec = metadata.spec_sequence_masks is not None
        has_non_spec = has_prefill or has_decode
        inputs = inputs[: metadata.num_actual_tokens]
        residual = residual[: metadata.num_actual_tokens]
        if outer_residual is not None:
            outer_residual = outer_residual[: metadata.num_actual_tokens]

        spec_token_indices = None
        non_spec_token_indices = None
        if has_spec and has_non_spec:
            assert metadata.spec_token_indx is not None
            assert metadata.non_spec_token_indx is not None
            spec_token_indices = metadata.spec_token_indx
            non_spec_token_indices = metadata.non_spec_token_indx

        if has_spec:
            assert metadata.spec_state_indices_tensor is not None
            query_start_loc = metadata.spec_query_start_loc
            num_accepted_tokens = metadata.num_accepted_tokens
            assert query_start_loc is not None
            assert num_accepted_tokens is not None
            spec_state_indices = metadata.spec_state_indices_tensor[
                : metadata.num_spec_decodes
            ]
            # Mixed batches stay in their original row order; the kernels map
            # logical spec/non-spec rows instead of materializing both groups.
            ple_conv(
                inputs=inputs,
                residual=residual,
                conv_state=conv_state,
                conv_weights=conv_weights,
                state_indices=spec_state_indices,
                outer_residual=outer_residual,
                mode="spec",
                dilation=self.short_conv_dilation,
                query_start_loc=query_start_loc,
                num_accepted_tokens=num_accepted_tokens,
                spec_query_len=metadata.spec_query_len,
                token_indices=spec_token_indices,
            )

        if not has_non_spec:
            return

        state_indices = metadata.state_indices_tensor
        assert state_indices is not None
        if has_prefill:
            state_indices_d, state_indices_p = torch.split(
                state_indices, [num_decodes, num_prefills], dim=0
            )
            if non_spec_token_indices is None:
                inputs_d, inputs_p = torch.split(
                    inputs, [num_decode_tokens, num_prefill_tokens], dim=0
                )
                residual_d, residual_p = torch.split(
                    residual, [num_decode_tokens, num_prefill_tokens], dim=0
                )
                outer_residual_d: torch.Tensor | None = None
                outer_residual_p: torch.Tensor | None = None
                if outer_residual is not None:
                    outer_residual_d, outer_residual_p = torch.split(
                        outer_residual,
                        [num_decode_tokens, num_prefill_tokens],
                        dim=0,
                    )
                token_indices_d = None
                token_indices_p = None
            else:
                inputs_d = inputs_p = inputs
                residual_d = residual_p = residual
                outer_residual_d = outer_residual_p = outer_residual
                token_indices_d, token_indices_p = torch.split(
                    non_spec_token_indices,
                    [num_decode_tokens, num_prefill_tokens],
                    dim=0,
                )

            if has_decode:
                ple_conv(
                    inputs=inputs_d,
                    residual=residual_d,
                    conv_state=conv_state,
                    conv_weights=conv_weights,
                    state_indices=state_indices_d,
                    outer_residual=outer_residual_d,
                    mode="decode",
                    dilation=self.short_conv_dilation,
                    has_initial_states=metadata.has_initial_states_d,
                    token_indices=token_indices_d,
                )

            query_start_loc = metadata.query_start_loc_p
            if query_start_loc is None:
                raise ValueError("query_start_loc is required for prefill short-conv")
            has_initial_states = metadata.has_initial_states_p
            if has_initial_states is None:
                raise ValueError(
                    "has_initial_states_p is required for prefill short-conv"
                )
            ple_conv(
                inputs=inputs_p,
                residual=residual_p,
                conv_state=conv_state,
                conv_weights=conv_weights,
                state_indices=state_indices_p,
                outer_residual=outer_residual_p,
                mode="prefill",
                dilation=self.short_conv_dilation,
                query_start_loc=query_start_loc,
                has_initial_states=has_initial_states,
                token_indices=token_indices_p,
            )
            if metadata.checkpoint is not None:
                assert metadata.non_spec_query_start_loc is not None
                self._checkpoint_exporter.export(
                    metadata.checkpoint,
                    raw_qkv=inputs,
                    conv_state=conv_state,
                    cu_seqlens=metadata.non_spec_query_start_loc,
                    token_indices=non_spec_token_indices,
                )
        else:
            num_decode_rows = (
                non_spec_token_indices.numel()
                if non_spec_token_indices is not None
                else inputs.size(0)
            )
            ple_conv(
                inputs=inputs,
                residual=residual,
                conv_state=conv_state,
                conv_weights=conv_weights,
                state_indices=state_indices[:num_decode_rows],
                outer_residual=outer_residual,
                mode="decode",
                dilation=self.short_conv_dilation,
                has_initial_states=metadata.has_initial_states_d,
                token_indices=non_spec_token_indices,
            )

    # State routing consumes the current request metadata on every replay.
    @eager_break_during_capture
    def _short_conv(
        self,
        inputs: torch.Tensor,
        residual: torch.Tensor,
        outer_residual: torch.Tensor | None,
    ) -> None:
        """Update convolution state, optionally fusing both residual additions."""
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        # Profiling omits all metadata or this Mamba entry. Short convolution
        # is a no-op there, but preserve the outer residual addition.
        if attn_metadata is None:
            if outer_residual is not None:
                residual.add_(outer_residual)
            return

        if not isinstance(attn_metadata, dict):
            raise RuntimeError(
                "PLE short-conv expects per-layer attention metadata dict "
                f"during inference, got {type(attn_metadata).__name__}."
            )

        layer_attn_metadata = attn_metadata.get(self.prefix)
        if layer_attn_metadata is None:
            if outer_residual is not None:
                residual.add_(outer_residual)
            return
        if not isinstance(layer_attn_metadata, PleShortConvAttentionMetadata):
            raise TypeError(
                "Expected PleShortConvAttentionMetadata for layer "
                f"'{self.prefix}', got "
                f"{type(layer_attn_metadata).__name__}."
            )

        conv_state = self.kv_cache[0]
        # Canonicalize both backend cache layouts to [slot, channel, window].
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        conv_weights = self.conv1d.weight.squeeze(1)

        state_capacity = self.conv_state_len + self.num_spec_tokens
        if state_capacity > 0:
            state_size = conv_state.size(-1)
            if state_size < state_capacity:
                raise RuntimeError(
                    "PLE short-conv cache is smaller than expected for "
                    f"dilated convolution: got {state_size}, "
                    f"expect at least {state_capacity}."
                )
            conv_state = conv_state[..., -state_capacity:]
        self._short_conv_dilated_dispatch(
            inputs=inputs,
            residual=residual,
            outer_residual=outer_residual,
            metadata=layer_attn_metadata,
            conv_state=conv_state,
            conv_weights=conv_weights.to(dtype=inputs.dtype),
        )

    def _run_short_conv(
        self,
        inputs: torch.Tensor,
        residual: torch.Tensor,
        outer_residual: torch.Tensor | None,
    ) -> None:
        """Advance the short-conv state slice by slice when a plan is active.

        The kernel reads its batch metadata from the forward context, so each
        slice runs under a context carrying only that slice's metadata; the
        slices are ordered, which is what makes the recurrent state correct.
        """
        raw = get_forward_context().attn_metadata
        metas = raw.get(self.prefix) if isinstance(raw, dict) else None
        if not isinstance(metas, list):
            self._short_conv(inputs, residual, outer_residual)
            return
        ctx_wide = get_forward_context()
        parent_wide = getattr(ctx_wide, "super_chunk_parent", None)
        if parent_wide is not None and self.prefix in parent_wide:
            # Whole step in one pass, on the parent metadata -- the same call a
            # plain step makes. A convolution over the residual stream reads
            # neighbouring rows, so it is not a row-local kernel and the
            # reference keeps such components on the parent ForwardBatch.
            with override_forward_context(
                replace(ctx_wide, attn_metadata=parent_wide)
            ):
                self._short_conv(inputs, residual, outer_residual)
            return
        ctx = get_forward_context()
        offset = 0
        for index, m in enumerate(metas):
            n = m.num_actual_tokens
            lo, hi = offset, offset + n
            with override_forward_context(slice_forward_context(ctx, index, [self.prefix])):
                self._short_conv(
                    inputs[lo:hi],
                    residual[lo:hi],
                    outer_residual[lo:hi] if outer_residual is not None else None,
                )
            offset = hi

    def _windowed_pass(
        self,
        hidden_states: torch.Tensor,
        embeddings: torch.Tensor,
        block_rows: int,
    ) -> bool:
        """Convolve block by block and write the result back in place.

        Prefix for block b is the `state_len` rows right before it, taken from
        the stream itself; the step's first block uses the conv state slot the
        pool already holds. The state slot is rewritten from the block's own
        tail each time, so the last block leaves the step's final state -- the
        same value the dense pass would leave.

        Only the single-request step is handled; a mixed step falls back to the
        whole-step call (see `forward`).
        """
        raw = get_forward_context().attn_metadata
        metas = raw.get(self.prefix) if isinstance(raw, dict) else None
        if isinstance(metas, list):
            # A planned step stores this group's metadata as a list of per-slice
            # children (`SuperChunkChildren`). This pass reads the WHOLE-STEP
            # fields and slices the row axis itself, so the entry it wants is
            # the parent's -- the same lookup `_run_short_conv` makes right
            # below, and the reason the lean path used to never run under a
            # plan (two CAP-wide [rows, hc*H] buffers, 625 MiB each at 32000
            # rows, plus the 625 MiB contiguous request that OOMed 250K twice
            # on 2x5060Ti on 2026-11-14).
            parent = getattr(get_forward_context(), "super_chunk_parent", None)
            if parent is None or self.prefix not in parent:
                vram_ledger.gate(
                    "ple_windowed",
                    f"plan has no parent entry for {self.prefix} "
                    f"({len(metas)} slices): the CAP-wide path runs instead",
                )
                return False
            metas = parent[self.prefix]
            vram_ledger.gate(
                "ple_windowed",
                f"planned step: using the parent entry ({type(metas).__name__})",
            )
        meta = metas
        if not isinstance(meta, PleShortConvAttentionMetadata):
            vram_ledger.gate("ple_windowed", f"metadata is {type(meta).__name__}")
            return False
        qsl = meta.query_start_loc_p
        state_indices = meta.state_indices_tensor_p
        has_init = meta.has_initial_states_p
        if qsl is None or state_indices is None or has_init is None:
            vram_ledger.gate("ple_windowed", "parent fields are None")
            return False
        if qsl.numel() != 2 or state_indices.numel() != 1:
            vram_ledger.gate(
                "ple_windowed",
                f"qsl={qsl.numel()} states={state_indices.numel()} (needs 2/1)",
            )
            return False
        vram_ledger.gate(
            "ple_windowed", "RAN: block-windowed pass, no CAP-wide buffers"
        )

        conv_state = self.kv_cache[0]
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        state_capacity = self.conv_state_len + self.num_spec_tokens
        conv_state = conv_state[..., -state_capacity:]
        weights = self.conv1d.weight.squeeze(1).to(dtype=hidden_states.dtype)
        slot = state_indices[:1]
        num_tokens = hidden_states.shape[0]
        state_len = self.conv_state_len

        for lo in range(0, num_tokens, block_rows):
            hi = min(lo + block_rows, num_tokens)
            sl = slice(lo, hi)
            gated = torch.empty_like(hidden_states[sl])
            conv_in = torch.empty_like(hidden_states[sl])
            kv, _ = self.kv_proj(embeddings[sl])
            key, value = kv.split(self.kv_proj.output_sizes, dim=-1)
            ple_gate(
                key,
                value,
                hidden_states[sl],
                self.norm_key.weight,
                self.norm_query.weight,
                self.norm_conv.weight,
                self.norm_key.eps,
                gated_out=gated,
                normed_out=conv_in,
            )
            if lo == 0:
                init = has_init[:1]
            else:
                # The prefix is already in the slot: the previous block left its
                # own tail there (see the write after `ple_conv`). Indexing
                # `conv_in` with absolute row offsets -- the old code -- cannot
                # work: `conv_in` is BLOCK-local (`empty_like(hidden_states[sl])`),
                # so with `block_rows` = the inner chunk it read rows of the
                # current block, or none at all
                # ("size of tensor a (9) must match tensor b (0) at dim 2",
                # 2x5060Ti 2026-11-14). The pass was only ever correct for a
                # one-block step, which `forward` never calls it for.
                init = torch.ones(1, dtype=torch.bool, device=hidden_states.device)
            ple_conv(
                inputs=conv_in,
                residual=gated,
                conv_state=conv_state,
                conv_weights=weights,
                state_indices=slot,
                outer_residual=hidden_states[sl],
                mode="prefill",
                dilation=self.short_conv_dilation,
                query_start_loc=torch.tensor(
                    [0, hi - lo], dtype=torch.int32, device=hidden_states.device
                ),
                has_initial_states=init,
            )
            if hi < num_tokens:
                # Leave THIS block's tail in the slot: it is the next window's
                # prefix. Idempotent with what the kernel itself writes as the
                # block's final state, and never done for the last block (that
                # value must come from the kernel, spec slots included).
                conv_state[slot, :, -state_len:].copy_(
                    conv_in[-state_len:].transpose(0, 1)
                )
            hidden_states[sl].copy_(gated)
        return True

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> torch.Tensor:
        input_ids = input_ids.reshape(-1)
        if (
            not self.use_sequence_parallel
            and input_ids.shape[0] != hidden_states.shape[0]
        ):
            raise ValueError(
                "PLE expects input_ids and hidden_states to have the same "
                f"token length, got {input_ids.shape[0]} and "
                f"{hidden_states.shape[0]} (layer_idx={self.layer_idx}, "
                f"qsl={query_start_loc[:8].tolist()}, "
                f"ngram={tuple(ngram_context.shape)})"
            )
        embeddings = self.ple_embedding(
            hidden_states,
            input_ids,
            query_start_loc,
            ngram_context,
        )
        assert embeddings.shape[0] == hidden_states.shape[0]
        embeddings = self._dequantize_embeddings(embeddings, hidden_states.dtype)
        # Super-chunk: gated/normed are CAP-wide outputs, but the kv_proj
        # intermediate ([T, hc*H + H] = 800 MiB at CAP=32768) is a pure
        # temporary. Run the projection + gate per inner-sized row block
        # (SGLang engram super_chunk_token_plan parity) so only the two
        # outputs stay CAP-sized.
        num_tokens = hidden_states.shape[0]
        block_rows = int(self._ple_gate_block_rows) if self._ple_gate_block_rows else 0
        # Whole-token windowed pass (reference split): every block convolves
        # itself inside a window prefixed by the previous `state_len` rows, and
        # the gated result is written straight back into the residual. That is
        # what keeps the two CAP-wide buffers from existing at all -- peak is
        # the residual plus one block. SGLang: "Each pass convolves one
        # token-axis block per row, prefixed by a gather of the state_len tokens
        # right before the window ... outputs and the final state match the
        # single dense conv column for column" (engram/qwen4_exp _forward_rows).
        if (
            block_rows
            and num_tokens > block_rows
            and not self.use_sequence_parallel
            and os.environ.get("LVLLM_PLE_WHOLE_WINDOW", "1") == "1"
            and self._windowed_pass(hidden_states, embeddings, block_rows)
        ):
            return hidden_states
        gated_output = torch.empty_like(hidden_states)
        conv_input = torch.empty_like(hidden_states)
        if block_rows and num_tokens > block_rows:
            for lo in range(0, num_tokens, block_rows):
                sl = slice(lo, min(lo + block_rows, num_tokens))
                kv, _ = self.kv_proj(embeddings[sl])
                key, value = kv.split(self.kv_proj.output_sizes, dim=-1)
                ple_gate(
                    key,
                    value,
                    hidden_states[sl],
                    self.norm_key.weight,
                    self.norm_query.weight,
                    self.norm_conv.weight,
                    self.norm_key.eps,
                    gated_out=gated_output[sl],
                    normed_out=conv_input[sl],
                )
        else:
            kv, _ = self.kv_proj(embeddings)
            key, value = kv.split(self.kv_proj.output_sizes, dim=-1)
            ple_gate(
                key,
                value,
                hidden_states,
                self.norm_key.weight,
                self.norm_query.weight,
                self.norm_conv.weight,
                self.norm_key.eps,
                gated_out=gated_output,
                normed_out=conv_input,
            )
        if self.use_sequence_parallel:
            # Only convolution needs full tokens. Add residuals on local shards.
            conv_input = sp_all_gather(conv_input)[: input_ids.shape[0]]
            # Metadata may omit padding tokens or all tokens during profiling.
            conv_output = torch.zeros_like(conv_input)
            self._run_short_conv(conv_input, conv_output, outer_residual=None)
            gated_output.add_(sp_shard(conv_output))
            gated_output.add_(hidden_states)
        else:
            self._run_short_conv(conv_input, gated_output, hidden_states)
        return gated_output


__all__ = [
    "Qwen4ExpPLEGroupedNorm",
    "Qwen4ExpPLELayer",
]
