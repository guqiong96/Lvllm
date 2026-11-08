# Super-chunk port (vLLM side) — design and status

Reference implementation: `sglang/python/sglang/srt/layers/attention/super_chunk_backend.py`
plus the model-side plan loops (see the scope table at the bottom).

## Design (must hold for every step)

1. **The scheduler admits up to `LK_GPU_PREFILL_SUB_M` tokens per step.**
   `vllm/v1/core/sched/scheduler.py` raises `max_num_scheduled_tokens` to
   `max(scheduler value, SUB_M)`.
2. **Every component except the lk_moe MoE walks that forward in `inner`-sized
   slices.** `inner` is `--max-num-batched-tokens` (a parameter; no literal
   anywhere). lk_moe alone consumes the whole SUB_M batch, so its H2D staging
   happens once per layer.
3. **Cuts** land on the inner grid and on every sequence boundary; a cut inside
   a sequence is snapped down to a multiple of the consuming backend's
   compression ratio measured from that sequence's start (QSA). Implemented in
   `vllm/v1/worker/gpu/super_chunk_plan.py::compute_token_bounds`.
4. **No fallback.** Anything that does not match the design fails: either the
   shapes raise naturally (slice arithmetic, kernel) or the code raises with
   the numbers. There is no "detect and quietly run the old path" branch and no
   `try/except`. In the production configs a wide prefill always takes the
   split path; if it cannot, that is a bug and it must be visible.

## Done

- `vllm/v1/worker/gpu/super_chunk_plan.py` — cuts + `SuperChunkPlan`
  (committed, unit-checked: 64K→64×1024, packed 40000+25536→9 slices with the
  boundary kept, QSA ratio 16 snapping, short batches single-slice).
- `scheduler.py` — SUB_M admission + `super_chunk_inner` from the parameter.
- Token-axis buffers (model_runner / speculator / indexer / sparse_swa /
  flashinfer b12x) span `max(inner, SUB_M)` = the forward width.
- `routed_experts.py` — `cfg.max_batch_size = max(inner, SUB_M)` so lk_moe sees
  the whole SUB_M batch.

## Done (this port)

- Plan: built once per prefill step in `model_runner` from
  `input_batch.num_scheduled_tokens`; `inner` is `--max-num-batched-tokens`, cut
  alignment is the model's compression ratio. Exposed on `ForwardContext`
  (`super_chunk_plan`).
- Metadata: `AttentionGroup.build_metadata` returns one metadata per slice;
  `narrow_common_attn_metadata` cuts every per-row and per-token field
  (`seq_lens = context + query consumed up to the slice end`) and drops the
  layout caches. Each slice keeps its own rows of the kernel block table.
- Attention: `MLACommonImpl.forward_impl` and `unified_attention_with_output`
  walk the slices and write back `output[lo:hi]`; the KV-cache writes walk the
  same slices (`unified_kv_cache_update`, `unified_mla_kv_cache_update`).
- Recurrent / model-level components walk the slices under
  `slice_forward_context(ctx, index)`: Qwen GDN, PLE short conv, QSA indexer and
  attention, GLM KDA, the MLA wrapper's sparse indexer, and DeepSeek-V4.1
  attention + `forward_kv`. DeepSeek-V4.1 engram hashing runs per slice too
  (token-order concatenation, request rows advanced slice by slice).
- Failure rule: a mismatch either raises naturally or raises with numbers; no
  warning-and-degrade branch and no `try/except`.

## Verified

`/tmp/opencode/check_super_chunk_plan.py` (CPU): bounds cover the batch, every
slice ≤ inner, `slot_mapping` contiguous, `seq_lens` advances per slice,
`req_idx`/block table map back to the original rows, packing mismatch raises,
and `slice_forward_context` cuts every layer's list to the same index while
leaving single-valued layers untouched.

## Next

- Hardware battery, one item per boot (quality → prefill sizes → decode →
  VRAM → profiler last); three boots so far each surfaced one first-execution
  bug, all fixed but not yet re-run.

## What the first successful boot must show

The static checks cannot prove the compiled path executes the loops; the first
boot has to confirm, in this order:

1. a prefill wider than `inner` logs the plan (slice count = ceil(width/inner),
   every slice <= inner, cuts on request boundaries);
2. slice metadata agrees across layers (`slice_forward_context` raises if not);
3. each slice's `seq_lens` ends at its own last token and the next slice starts
   one token later (KV hand-off);
4. `lk_moe` is called once per layer with the whole window (component-wise
   design), not once per slice;
5. quality gate passes, then 32K/64K prefill tok/s and peak VRAM, then decode,
   then the profiler last.

If a component's loop turns out to be baked at trace time (model code inside a
compiled region reads the plan as a Python value), the symptom is a full-width
attention call with list-valued metadata, i.e. an immediate attribute error —
not a silent wrong result.

## Consumer audit (four production models)

Every place that reads `forward_context.attn_metadata` on a prefill step, and
where it sits relative to the plan:

| model | reader | status |
|---|---|---|
| Qwen3.8 | generic `Attention` (full-attention layers) | sliced in `unified_attention_with_output` / `unified_kv_cache_update` |
| Qwen3.8 | `QwenGatedDeltaNetAttention` (linear layers) | own per-slice loop |
| Qwen3.8 | PLE short conv | own per-slice loop |
| Qwen3.8 | QSA attention (incl. its indexer and `qsa_indexer` ops) | own per-slice loop; indexer runs inside its slice |
| Qwen3.6 | generic `Attention` + `QwenGatedDeltaNetAttention` | as above |
| DeepSeek-V4.1 | `attention.forward` / `forward_kv` (MLA impl, compressor, indexer) | own per-slice loop; compressor/indexer are inside it |
| DeepSeek-V4.1 | engram n-gram hash (before the decoder layers) | per-slice hash, request rows advanced by slice |
| GLM-5.3 | KDA linear layers | own per-slice loop |
| GLM-5.3 | MLA wrapper (`mla.py`): projections + sparse indexer + MLA | whole module per slice, so the indexer and the attention it feeds stay in the same slice |

Not token-axis: `hy_v3` uses `HpcRopeNorm` (not one of these models); the
ROCm-only readers (`rocm_*`) are out of scope on these cards.

## Script parameters (aligned with the launch scripts)

All 20 `commands/serve_*.sh` now carry the same knobs as their
`sglang/launch/sglang_serve_*.sh` counterpart: the same `LK_*` values, the same
TP size, `--max-num-seqs`, `--max-num-batched-tokens` and
`--gpu-memory-utilization`. The only vLLM-side flag is `--max-model-len -1`,
which asks vLLM to fit the context to the KV cache it can actually allocate —
SGLang has no equivalent because its pool capacity is already that limit.

Known ordering caveat for the first boot: with the extensible KV cache, the
auto-fit runs against the pre-warmup memory estimate and the final block count
is settled after warmup. If the settled blocks cannot hold the fitted
`max_model_len`, this is the ordering, not the pool.

## Differences from the sglang checklist

Checked against `memory/state/lsglang.md` item 6, `memory/topics/prefill.md`
("搬给 lvllm 的最小路径"), and the lsglang-x ledger's super-chunk notes.

| sglang rule | here | note |
|---|---|---|
| admit a SUB_M window only when it is larger than the chunk size | same (`super_chunk_size > inner`) | |
| cut at sequence boundaries, never split a request | same, plus the QSA-ratio snap | empty slice / bad packing raise |
| one attention wrapper around the raw backend for every model | per-component loops reading a metadata list | only the four production models are covered; any other model with SUB_M set fails loudly |
| every child takes its own TP reduction (`defer_all_reduce` passthrough) | not applicable in this port: the model forward stays full-width (sglang's model forward does too — its wrapper covers attention only), so the projections reduce once per step | dense activations stay SUB_M-wide, exactly as in sglang |
| MoE once per layer (lk_moe sees the whole window) | same: one call per layer with the whole window (`cfg.max_batch_size = max(inner, SUB_M)`) | |
| dsa_indexer owns its row budget, no model-side loop | explicit per-slice indexer calls | equivalent, one more place to keep in sync |
| `_SLICEABLE_KWARGS` (incl. topk indices) sliced per child | the top-k buffer is written for the batch it is given, starting at row 0, so the indexer and the attention it feeds run **interleaved** inside the same slice (a whole-layer per-slice loop in the MLA wrapper) | same requirement, enforced by order |
| MTP / decode tail sees the same state (state on `draft_runner.attn_backend`) | the plan exists only on prefill steps; decode and draft-extend are untouched | no equivalent bug surface |
| fused boundaries (mHC post) must sit inside the inner loop | hyperconnection plumbing already blocks at `max_num_batched_tokens`; dense projections do not | same class of risk at very long prompts |
| 32K TTFT ≤ 16.2 s and the quality gate | not measured yet | no boot has completed the battery |

## Scope on the sglang side (27 commits, +8,599/−1,535, 58 files)

| area | files | examples |
|---|---|---|
| models | 23 | `qwen4_exp.py` (+492), `deepseek_v4.py` (+191), `deepseek_v4_mhc.py`, `glm5_next.py`, `qwen3_5.py`, `qwen4_exp_mtp.py`, `deepseek_v2.py` |
| layers/attention | 20 | `super_chunk_backend.py` (+538), `qsa/qsa_indexer.py`, `deepseek_v4_backend.py`, `hybrid_linear_attn_backend.py`, `graph_variants.py` |
| layers | 11 | `hyperconnection.py` (+101), `engram.py`, `engram_nvme.py/.cpp`, `logprob_processor.py`, `n_gram_embedding.py`, `vocab_parallel_embedding.py` |
| model_executor | 6 | `attention_backend_setup.py`, `pool_configurator.py`, `load_model_utils.py`, `full_cuda_graph_backend.py` |
| speculative / managers / mem_cache | 3–4 each | `eagle_worker_v2.py`, `scheduler.py`, `batch_result_processor.py`, SWA allocator, `kv_cache_configurator.py` |
| utils / environ / warmup | 6 | `get_super_chunk_size`, switches, warmup shapes |

Known traps the sglang history had to fix (do not re-learn them):
cut children at sequence boundaries (3 commits), ratio-aligned cuts (3),
TP reduction handed to sub-chunks (2), logprob chunk at prefill granularity,
DSv4 must not receive child views, diagnostics behind `LK_SC_DEBUG`.
