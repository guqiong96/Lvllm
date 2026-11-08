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
4. **Capability gate** (copied from the sglang wrapper, kept, but never
   silent): a batch that is not a plain extend — cuda-graph capture,
   spec-decode draft-extend, TBO, DP-attention padding, a slice that would
   straddle a request, or a packing that does not add up — takes the plain
   single-metadata forward **after logging the exact reason**. Invariant
   violations log an error naming the planning bug; they are not a supported
   mode. No `try/except`: every refusal path states its reason.
   In the production configs (`FULL_DECODE_ONLY`, DP=1, no TBO, no spec in
   prefill) none of these gates can fire, so a prefill wider than `inner`
   always takes the split path.

## Done

- `vllm/v1/worker/gpu/super_chunk_plan.py` — cuts + `SuperChunkPlan`
  (committed, unit-checked: 64K→64×1024, packed 40000+25536→9 slices with the
  boundary kept, QSA ratio 16 snapping, short batches single-slice).
- `scheduler.py` — SUB_M admission + `super_chunk_inner` from the parameter.
- Token-axis buffers (model_runner / speculator / indexer / sparse_swa /
  flashinfer b12x) span `max(inner, SUB_M)` = the forward width.
- `routed_experts.py` — `cfg.max_batch_size = max(inner, SUB_M)` so lk_moe sees
  the whole SUB_M batch.

## Next (mechanical, in this order)

1. **Plan plumbing**: `model_runner.execute_model` builds the plan once per
   prefill step from `input_batch.num_scheduled_tokens` (cut_align from the
   layer's backend ratio) and exposes it through the forward context.
2. **Per-slice attention metadata**: `AttentionGroup.build_metadata` returns one
   metadata per slice when a plan is active (narrow the
   `CommonAttentionMetadata`: `query_start_loc` shifted, `seq_lens =
   context + consumed`, `slot_mapping` sliced).
3. **Attention loop**: `MLA.forward` (and the QSA path) iterates the slices,
   calls the backend per slice on `q[lo:hi]`, writes `out[lo:hi]`.
4. **Model-side loops** (the 492/191 lines on the sglang side): FLA
   (`QwenGatedDeltaNetAttention`), QSA indexer, hyperconnection — each walks the
   same plan; MoE stays full-width.
5. **Capability gate** in one place, so an unsupported batch silently takes the
   plain forward.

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
