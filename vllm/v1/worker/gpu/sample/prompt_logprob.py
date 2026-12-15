# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable
from dataclasses import dataclass

import os

import numpy as np
import torch

from vllm.config.model import LogprobsMode
from vllm.logger import init_logger
from vllm.sampling_params import SamplingParams
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.logprob import (
    compute_token_logprobs,
    compute_topk_scores,
)

logger = init_logger(__name__)

CHUNK_SIZE = 1024
# Bytes of rows x vocab logits one chunk may hold, for the chunk rows and for a
# torch.topk call alike (~5.5 GiB at 1024 rows of a 152k vocab in bf16).
TOPK_MAX_BYTES = 128 << 20


def prompt_logprob_chunk_rows(
    vocab_size: int | None,
    logits_dtype: torch.dtype,
    max_rows: int = CHUNK_SIZE,
) -> int:
    """Rows per logits chunk for prompt logprobs.

    The chunk materializes ``rows x vocab`` logits (the all-gather output and
    the top-k workspace both scale with it), so the row count is bounded by the
    byte budget as well as by the engine's chunk size. 1024 rows at qwen3.6's
    248,320-token vocabulary is 486 MiB in bf16 -- measured 2026-11-11 on 2x5060
    Ti, that single buffer was the whole reason a prompt-logprobs request OOM'd
    while plain requests served fine. The element size comes from the dtype the
    head really writes, because the same elements cost twice the bytes in fp32.
    """
    if not vocab_size or vocab_size <= 0:
        return max(1, max_rows)
    budget = TOPK_MAX_BYTES // (vocab_size * logits_dtype.itemsize)
    return max(1, min(max_rows, budget))


_BUDGET_REPORTED: set[tuple] = set()


def note_logits_budget(logits: torch.Tensor, rows: int) -> None:
    """Say once when a chunk costs more than the budget its rows were capped with.

    The cap is derived from a configured dtype; the gathered tensor knows its own.
    An fp32 head or a caller that left chunk_rows at CHUNK_SIZE both widen this
    buffer past the promise, and nothing else in the engine sees it.
    """
    over = int(rows) * int(logits.shape[-1]) * logits.element_size()
    if over <= TOPK_MAX_BYTES:
        return
    key = (str(logits.dtype), int(rows), int(logits.shape[-1]))
    if key in _BUDGET_REPORTED:
        return
    _BUDGET_REPORTED.add(key)
    logger.warning(
        "[plp-budget] the rows are capped, the bytes are not: %d x %d vocab x %dB "
        "= %.0f MiB over the %.0f MiB budget",
        int(rows),
        int(logits.shape[-1]),
        logits.element_size(),
        over / 2**20,
        TOPK_MAX_BYTES / 2**20,
    )


@dataclass(slots=True)
class _TokenIdScores:
    token_ids: torch.Tensor  # [num_rows, num_ids], on device
    pad: torch.Tensor  # [num_rows, num_ids] bool, True at padded columns
    scores: torch.Tensor | None = None  # [num_rows, num_ids], filled per chunk


class PromptLogprobsWorker:
    def __init__(
        self,
        max_num_reqs: int,
        device: torch.device,
        *,
        logprobs_mode: LogprobsMode = "raw_logprobs",
        vocab_size: int | None,
        logits_dtype: torch.dtype,
    ):
        self.max_num_reqs = max_num_reqs
        self.device = device
        self.logprobs_mode = logprobs_mode
        # Rows per logits chunk; see prompt_logprob_chunk_rows().
        self.chunk_rows = prompt_logprob_chunk_rows(vocab_size, logits_dtype)
        if vocab_size:
            # This buffer is not live at the census, so nothing else says it.
            logger.info(
                "[plp-budget] vocab=%d dtype=%s rows=%d buffer=%.0f MiB",
                vocab_size,
                logits_dtype,
                self.chunk_rows,
                self.chunk_rows * vocab_size * logits_dtype.itemsize / 2**20,
            )

        self.uses_prompt_logprobs = np.zeros(self.max_num_reqs, dtype=bool)
        self.num_prompt_logprobs = np.zeros(self.max_num_reqs, dtype=np.int32)
        self.prompt_logprob_start = np.zeros(self.max_num_reqs, dtype=np.int32)
        # req_idx -> list of in-progress LogprobsTensors
        self.in_progress_prompt_logprobs: dict[str, list[LogprobsTensors]] = {}
        # req_id -> fixed-ID scoring state
        self.token_id_scores: dict[str, _TokenIdScores] = {}

    def add_request(self, req_id: str, req_idx: int, sampling_params: SamplingParams):
        uses_prompt_logprobs = sampling_params.prompt_logprobs is not None
        self.uses_prompt_logprobs[req_idx] = uses_prompt_logprobs
        self.num_prompt_logprobs[req_idx] = sampling_params.prompt_logprobs or 0
        self.prompt_logprob_start[req_idx] = sampling_params.prompt_logprob_start or 0
        if uses_prompt_logprobs:
            self.in_progress_prompt_logprobs[req_id] = []
        if sampling_params.prompt_logprob_token_ids is not None:
            ids = sampling_params.prompt_logprob_token_ids
            # Decoded arrays may be read-only; torch.from_numpy warns on those.
            if not ids.flags.writeable:
                ids = ids.copy()
            ids = async_tensor_h2d(ids, self.device, torch.int64)
            self.token_id_scores[req_id] = _TokenIdScores(ids.clamp_min(0), ids < 0)

    def remove_request(self, req_id: str) -> None:
        self.in_progress_prompt_logprobs.pop(req_id, None)
        self.token_id_scores.pop(req_id, None)

    def compute_prompt_token_id_logprobs(
        self,
        logits_fn: Callable[[torch.Tensor], torch.Tensor],
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        prompt_lens: np.ndarray,
    ) -> dict[str, torch.Tensor]:
        """Fill scores row (prompt row - start) per chunk; emit on the last."""
        if not self.token_id_scores:
            return {}
        logits_mode = self.logprobs_mode in ("raw_logits", "processed_logits")
        out: dict[str, torch.Tensor] = {}
        for i, req_id in enumerate(input_batch.req_ids):
            req = self.token_id_scores.get(req_id)
            if req is None:
                continue
            req_idx = input_batch.idx_mapping_np[i]
            prompt_len = int(prompt_lens[req_idx])
            start = int(self.prompt_logprob_start[req_idx])
            chunk_start = int(input_batch.num_computed_prefill_tokens_np[i])
            chunk_end = chunk_start + int(input_batch.num_scheduled_tokens[i])
            # Skip decode steps and, as compute_prompt_logprobs does, requests
            # resumed after preemption: their scores were already emitted.
            if chunk_start >= prompt_len or prompt_len < input_batch.prefill_len_np[i]:
                self.token_id_scores.pop(req_id, None)
                continue
            if req.scores is None:
                if chunk_start > start:
                    # This prefill starts past the first scored row, so those
                    # rows will never be written; drop the request instead of
                    # emitting a buffer with unwritten rows.
                    self.token_id_scores.pop(req_id, None)
                    continue
                req.scores = torch.empty_like(req.token_ids, dtype=torch.float32)
            # The last prompt row predicts the first decode token; skip it.
            lo = max(start, chunk_start)
            hi = min(chunk_end, prompt_len - 1)
            base = int(input_batch.query_start_loc_np[i]) - chunk_start
            for a in range(lo, hi, self.chunk_rows):
                b = min(a + self.chunk_rows, hi)
                logits = logits_fn(hidden_states[base + a : base + b])
                note_logits_budget(logits, logits.shape[0])
                ids = req.token_ids[a - start : b - start]
                req.scores[a - start : b - start] = (
                    logits.gather(-1, ids)
                    if logits_mode
                    else compute_token_logprobs(logits, ids)
                )
            if chunk_end >= prompt_len:
                req.scores.masked_fill_(req.pad, float("-inf"))
                out[req_id] = req.scores
                self.token_id_scores.pop(req_id, None)
        return out

    def compute_prompt_logprobs(
        self,
        logits_fn: Callable[[torch.Tensor], torch.Tensor],
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        # [max_num_reqs, max_model_len]
        all_token_ids: torch.Tensor,
        # [max_num_reqs]
        num_computed_tokens: torch.Tensor,
        # [max_num_reqs]
        prompt_lens: np.ndarray,
    ) -> dict[str, LogprobsTensors]:
        idx_mapping_np = input_batch.idx_mapping_np
        needs_prompt_logprobs = self.uses_prompt_logprobs[idx_mapping_np]
        if not np.any(needs_prompt_logprobs):
            # Common case: No request asks for prompt logprobs.
            return {}

        if os.environ.get("VLLM_DEBUG_NAN_OUTPUT"):
            import torch as _t

            if not _t.cuda.is_current_stream_capturing():
                print(
                    f"[plp-total] hidden_total={tuple(hidden_states.shape)} "
                    f"num_tokens={input_batch.num_tokens} "
                    f"queue={input_batch.num_scheduled_tokens[:4].tolist()} "
                    f"prompt_lens={prompt_lens[:4].tolist()}",
                    flush=True,
                )

        num_prompt_logprobs = self.num_prompt_logprobs[idx_mapping_np]
        prompt_logprob_start = self.prompt_logprob_start[idx_mapping_np]
        prompt_lens = prompt_lens[idx_mapping_np]
        computed_prefill = input_batch.num_computed_prefill_tokens_np
        includes_prompt = computed_prefill < prompt_lens
        # NOTE(woosuk): If the request was resumed after preemption, its prompt
        # logprobs must have been computed before preemption. Skip.
        resumed_after_prompt = prompt_lens < input_batch.prefill_len_np
        needs_prompt_logprobs &= includes_prompt & ~resumed_after_prompt
        if not np.any(needs_prompt_logprobs):
            return {}

        # get the maximum number in this batch
        requested_num_prompt_logprobs = num_prompt_logprobs[needs_prompt_logprobs]
        max_num_prompt_logprobs = (
            -1
            if np.any(requested_num_prompt_logprobs == -1)
            else int(requested_num_prompt_logprobs.max())
        )

        # Get the prompt logprobs token_ids.
        prompt_logprobs_token_ids = get_prompt_logprobs_token_ids(
            input_batch.num_tokens,
            input_batch.query_start_loc,
            input_batch.idx_mapping,
            num_computed_tokens,
            all_token_ids,
        )
        prompt_token_ids, prompt_logprobs, prompt_ranks = (
            compute_prompt_logprobs_with_chunking(
                prompt_logprobs_token_ids,
                hidden_states[: input_batch.num_tokens],
                logits_fn,
                max_num_prompt_logprobs,
                self.logprobs_mode,
                chunk_rows=self.chunk_rows,
            )
        )

        pos_after_step = computed_prefill + input_batch.num_scheduled_tokens
        is_prompt_chunked = pos_after_step < prompt_lens

        query_start_loc_np = input_batch.query_start_loc_np
        prompt_logprobs_dict: dict[str, LogprobsTensors] = {}
        for i, req_id in enumerate(input_batch.req_ids):
            if not needs_prompt_logprobs[i]:
                continue

            req_is_prompt_chunked = is_prompt_chunked[i]
            req_num_prompt_logprobs = int(num_prompt_logprobs[i])
            start_idx = query_start_loc_np[i]
            end_idx = query_start_loc_np[i + 1]
            assert start_idx < end_idx, (
                f"start_idx ({start_idx}) >= end_idx ({end_idx})"
            )
            if not req_is_prompt_chunked:
                end_idx -= 1
            # Skip rows before prompt_logprob_start.
            start_idx += max(int(prompt_logprob_start[i]) - int(computed_prefill[i]), 0)

            width = (
                prompt_logprobs.shape[1]
                if req_num_prompt_logprobs == -1
                else req_num_prompt_logprobs + 1
            )
            # no logprobs if start_idx >= end_idx
            logprobs = (
                None
                if start_idx >= end_idx
                else LogprobsTensors(
                    logprob_token_ids=prompt_token_ids[start_idx:end_idx, :width],
                    logprobs=prompt_logprobs[start_idx:end_idx, :width],
                    selected_token_ranks=prompt_ranks[start_idx:end_idx],
                )
            )

            prompt_logprobs_list = self.in_progress_prompt_logprobs[req_id]
            if os.environ.get("VLLM_DEBUG_NAN_OUTPUT"):
                # Which steps actually contribute rows, and where they land.
                print(
                    f"[plp-step] {req_id} computed={int(computed_prefill[i])} "
                    f"scheduled={int(input_batch.num_scheduled_tokens[i])} "
                    f"prompt_len={int(prompt_lens[i])} "
                    f"start={int(prompt_logprob_start[i])} "
                    f"chunked={req_is_prompt_chunked} "
                    f"rows=[{start_idx},{end_idx}) "
                    f"pieces_before={len(prompt_logprobs_list)} "
                    f"emit={logprobs is not None}",
                    flush=True,
                )
            if os.environ.get("VLLM_DEBUG_NAN_OUTPUT") and logprobs is not None:
                _f = torch.isfinite(logprobs.logprobs)
                print(f"[plp-piece] {req_id} logprobs={tuple(logprobs.logprobs.shape)} "
                      f"finite_rows={int(_f.any(dim=-1).sum())}", flush=True)
            if logprobs is not None and (req_is_prompt_chunked or prompt_logprobs_list):
                prompt_logprobs_list.append(logprobs)
            if req_is_prompt_chunked:
                # Prompt is chunked. Do not return the logprobs yet.
                continue

            if prompt_logprobs_list:
                # Merge the in-progress logprobs.
                logprobs = LogprobsTensors.cat(prompt_logprobs_list)
                prompt_logprobs_list.clear()

            if logprobs is None:
                continue

            prompt_logprobs_dict[req_id] = logprobs
        return prompt_logprobs_dict


@triton.jit
def _prompt_logprobs_token_ids_kernel(
    prompt_logprobs_token_ids_ptr,
    query_start_loc_ptr,
    idx_mapping_ptr,
    num_computed_tokens_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    BLOCK_SIZE: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx)

    query_start = tl.load(query_start_loc_ptr + batch_idx)
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1)
    query_len = query_end - query_start

    num_computed_tokens = tl.load(num_computed_tokens_ptr + req_state_idx)
    for i in range(0, query_len, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < query_len
        # NOTE(woosuk): We should shift the pos by one
        # because the logprob is computed for the next token.
        target_pos = num_computed_tokens + 1 + block
        token_ids = tl.load(
            all_token_ids_ptr + req_state_idx * all_token_ids_stride + target_pos,
            mask=mask,
        )
        tl.store(
            prompt_logprobs_token_ids_ptr + query_start + block, token_ids, mask=mask
        )


def get_prompt_logprobs_token_ids(
    num_tokens: int,
    query_start_loc: torch.Tensor,
    idx_mapping: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    all_token_ids: torch.Tensor,
) -> torch.Tensor:
    token_ids = torch.empty(num_tokens, dtype=torch.int64, device=idx_mapping.device)
    num_reqs = idx_mapping.shape[0]
    _prompt_logprobs_token_ids_kernel[(num_reqs,)](
        token_ids,
        query_start_loc,
        idx_mapping,
        num_computed_tokens,
        all_token_ids,
        all_token_ids.stride(0),
        BLOCK_SIZE=1024,
    )
    return token_ids


def compute_prompt_logprobs_with_chunking(
    prompt_token_ids: torch.Tensor,
    prompt_hidden_states: torch.Tensor,
    logits_fn: Callable[[torch.Tensor], torch.Tensor],
    num_prompt_logprobs: int,
    logprobs_mode: LogprobsMode = "raw_logprobs",
    chunk_rows: int = CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Since materializing the full prompt logits can take too much memory,
    # we compute it in chunks.
    #
    # Never score past the rows this forward produced: a super-chunk step
    # can hand a buffer narrower than the prompt; the rest is unwritten.
    num_tokens = min(prompt_token_ids.shape[0], prompt_hidden_states.shape[0])
    token_ids: torch.Tensor | None = None
    scores: torch.Tensor | None = None
    ranks: torch.Tensor | None = None
    logits_mode = logprobs_mode in ("raw_logits", "processed_logits")
    prompt_token_ids = prompt_token_ids.to(torch.int64)
    for start_idx in range(0, num_tokens, chunk_rows):
        end_idx = start_idx + chunk_rows
        # NOTE(woosuk): logits_fn can be slow because it involves all-gather.
        prompt_logits = logits_fn(prompt_hidden_states[start_idx:end_idx])
        note_logits_budget(prompt_logits, prompt_logits.shape[0])
        if os.environ.get("VLLM_DEBUG_NAN_OUTPUT"):
            # Prompt logprobs never go through the sampler, so the sampler-side
            # probe cannot see them: this is where a long prompt's rows land.
            import torch as _t

            if not _t.cuda.is_current_stream_capturing():
                _bad = ~_t.isfinite(prompt_logits)
                with _t.no_grad():
                    _h = prompt_hidden_states[start_idx:end_idx]
                    _hamax = _h.detach().float().abs().amax(dim=-1)
                print(
                    f"[plp-chunk] rows=[{start_idx},{end_idx}) "
                    f"hidden={tuple(_h.shape)} amax_first={round(float(_hamax[0]), 4)} "
                    f"amax_max={round(float(_hamax.max()), 4)} "
                    f"logits_bad={int(_bad.sum())} "
                    f"bad_rows={_bad.any(dim=-1).nonzero().flatten()[:4].tolist()}",
                    flush=True,
                )
        vocab_size = prompt_logits.shape[-1]
        requested_num = vocab_size if num_prompt_logprobs == -1 else num_prompt_logprobs
        # One byte budget, one home: the same TOPK_MAX_BYTES that sizes the
        # chunk rows, divided by the columns a topk call actually returns.
        rows_per_topk = max(
            1,
            TOPK_MAX_BYTES // ((requested_num + 1) * prompt_logits.element_size()),
        )
        for block_start in range(0, prompt_logits.shape[0], rows_per_topk):
            logits = prompt_logits[block_start : block_start + rows_per_topk]
            num_logits = len(logits)
            rows = slice(start_idx + block_start, start_idx + block_start + num_logits)
            tgt_token_ids = prompt_token_ids[rows]
            oov_mask = (tgt_token_ids < 0) | (tgt_token_ids >= vocab_size)
            # Multimodal placeholders may not belong to the output vocabulary.
            result = compute_topk_scores(
                logits,
                requested_num,
                tgt_token_ids.clamp(0, vocab_size - 1),
                logits_mode=logits_mode,
            )
            result.logprob_token_ids[:, 0] = tgt_token_ids
            result.logprobs[:, 0].masked_fill_(oov_mask, float("-inf"))
            result.selected_token_ranks.masked_fill_(oov_mask, vocab_size + 1)
            if os.environ.get("VLLM_DEBUG_NAN_OUTPUT"):
                _lp = result.logprobs
                _ids = prompt_token_ids[rows]
                _last = _lp.shape[-1] - 1
                print(
                    f"[plp-blk] start={start_idx} n={num_logits} "
                    f"logits_finite={bool(torch.isfinite(logits).all())} "
                    f"lp_finite_rows={int(torch.isfinite(_lp).any(dim=-1).sum())} "
                    f"ids_min={int(_ids.min())} ids_max={int(_ids.max())} "
                    f"gathered_last_finite="
                    f"{int(torch.isfinite(_lp[:, _last]).sum())}",
                    flush=True,
                )
            # Return token_ids as int32 to reduce peak memory usage.
            if num_logits == num_tokens:
                logprob_token_ids = result.logprob_token_ids.to(torch.int32)
                return logprob_token_ids, result.logprobs, result.selected_token_ranks
            if token_ids is None:
                size = num_tokens, result.logprobs.shape[1]
                token_ids = prompt_token_ids.new_empty(size, dtype=torch.int32)
                scores = result.logprobs.new_empty(size)
                ranks = result.selected_token_ranks.new_empty(num_tokens)
            assert scores is not None and ranks is not None
            token_ids[rows] = result.logprob_token_ids
            scores[rows] = result.logprobs
            ranks[rows] = result.selected_token_ranks
            # Free each block's results before ranking the next.
            del result
        del prompt_logits, logits
    if os.environ.get("VLLM_DEBUG_NAN_OUTPUT"):
        assert scores is not None
        _fin = torch.isfinite(scores)
        _per = [
            int(_fin[lo:lo + 512].any(dim=-1).sum())
            for lo in range(0, scores.shape[0], 512)
        ]
        print(
            f"[plp-out] scores={tuple(scores.shape)} num_tokens={num_tokens} "
            f"finite_rows_per_512={_per}",
            flush=True,
        )

    assert token_ids is not None and scores is not None and ranks is not None
    return token_ids, scores, ranks
