# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The declared peak: what the shapes promise before any kernel has run.

A profile run measures one step at one width and one short sequence, so a buffer
whose rows are traded against context length by a byte budget never appears in
the measured peak.  This module reads the budgets the kernels themselves enforce and
takes the step streams the worker measured from the model's own declaration;
headroom is the larger of the two.
"""

from vllm import envs
from vllm.config import VllmConfig

MiB = 1024**2


def indexer_logits_bytes(
    max_model_len: int, max_num_reqs: int, *, fp32_copy: bool
) -> int:
    """The largest indexer-logits transient at this context length, in bytes.

    Dense calls cap `rows x 4 x seq` per call: prefill by one budget, decode by
    another and by the rows a step actually has.  `fp32_copy` doubles the result
    because `as_fp32_logits` reads a second whole buffer.
    """
    prefill = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * MiB
    decode = envs.VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB * MiB
    step_rows = max(1, max_num_reqs) * 4 * max(1, max_model_len)
    return max(prefill, min(decode, step_rows)) * (2 if fp32_copy else 1)


def declared_terms(
    vllm_config: VllmConfig, *, step_streams: tuple[tuple[str, int], ...] = ()
) -> tuple[tuple[str, int], ...]:
    """The named bytes one admitted step holds at once. The one list of them.

    `max_model_len` is read as the model's own length: auto-fit can only shorten
    it, so sizing the peak here is an upper bound and needs no iteration. The
    terms are added because they are alive together: the step's rows sit in the
    model loop while the indexer's logits sit beside them, and a stream a
    component allocates inside itself is named by `declare_step_stream_bytes`.
    """
    parallel = vllm_config.parallel_config
    returns_fp32 = (
        vllm_config.kernel_config.sparse_indexer_topk_backend != "deep_select"
        or parallel.decode_context_parallel_size != 1
    )
    return (
        (
            "indexer_logits",
            indexer_logits_bytes(
                vllm_config.model_config.max_model_len,
                vllm_config.scheduler_config.max_num_seqs,
                fp32_copy=returns_fp32,
            ),
        ),
    ) + step_streams


def declared_peak_bytes(vllm_config: VllmConfig, *, step_streams: int) -> int:
    """The same promise as one number, summed by the one function that lists it."""
    return sum(
        value
        for _, value in declared_terms(
            vllm_config, step_streams=(("step_streams", step_streams),)
        )
    )


def headroom_bytes(observed: int, declared: int, card_peak: int = 0) -> int:
    """What a step may need: the largest of the step's two peaks and the promise.

    ``observed`` is torch's transient peak; ``card_peak`` is the step's drop in
    free memory, which also charges raw cudaMallocs and pool mappings torch
    never sees. ``declared`` is the worker's one ``declared_peak_bytes`` reading:
    asking twice would let the headroom and the promise the census quotes drift
    apart within one memory report.

    These three are channels reporting on ONE step, so the largest of them is
    the honest reading; coexisting buffers are added where they are named, in
    ``declared_peak_bytes``, never by adding channels.
    """
    return max(observed, card_peak, declared)
