#!/usr/bin/env bash
# qwen38_mtp_tp2_5060ti_164k - the MTP mirror at a context this card actually holds.
#
# Derived from serve_qwen38_mtp_tp2_5060ti_176k.sh by sed.  Two changes: the
# context (164,000, just under the measured 166,400 ceiling) and
# --disable-extensible-kv-cache.  The second one is what makes the account
# trustworthy rather than optimistic: with the extensible tier enabled,
# profile_cudagraph_memory() deliberately returns 0 and the graph cost is only
# discovered by the post-warmup recheck, whose margin (1.96 GiB) plus reserve
# growth (0.49 GiB) left 0.59 GiB for KV and refused even 176,000.  With it off,
# graphs are profiled up front (0.12 GiB) and the static gate reports 2.73 GiB
# against 16.98 KiB/token.  The reference reaches its 256K with a host KV tier,
# not device memory, so this device-only figure is the one to compare against.
#
# Everything below is the 176k mirror's own text, kept because the account it
# records is this tier's history:
#
# qwen38_mtp_tp2_5060ti_176k - a tier that does NOT fit, kept as the record of why.
#
# Derived from serve_qwen38_mtp_tp2_5060ti.sh by sed; the only functional change
# is --max-model-len (plus the log name).  262144 is out of reach under MTP on
# 2x5060 Ti, and this first guess at a lower tier turned out to be short as well:
# the static KV gate lets 176,000 through (2.87 GiB against 2.85 needed), but
# that figure is optimistic -- it is taken before CUDA graphs are captured and,
# with the extensible KV cache enabled, memory_profiler defers the graph cost to
# a post-warmup recheck, which found only 0.59 GiB left (its own margin and
# reserve growth, 1.96 + 0.49 GiB, are what the 2.87 had not charged).
#
# Measured with the extensible tier off, so CUDA-graph memory is profiled up
# front (it costs 0.12 GiB: --gpu-memory-utilization 0.9500 == 0.9421), the
# device ceiling for MTP on this card is 166,400 tokens: 2.73 GiB available
# against 16.98 KiB/token.  See serve_qwen38_mtp_tp2_5060ti_164k.sh for the
# tier that fits.
#
# LK_* and the serve budgets are copied verbatim from the sglang
# script; the flags below are vLLM spellings of the same knobs
# (memory/shared/launch.md §2):
#   --max-num-seqs            <- --max-running-requests
#   --max-num-batched-tokens  <- --chunked-prefill-size
#   --gpu-memory-utilization  <- NOT --mem-fraction-static.  sglang's fraction is
#     (weights + KV) / capacity, with activations and cuda graphs OUTSIDE it
#     (srt/arg_groups/memory_hook.py:58-61); vLLM's is the whole-device budget with
#     the activation reservation subtracted INSIDE it (utils/mem_utils.py:336 ->
#     v1/worker/gpu_worker.py:858) and an idle (1 - util) tail on top.  The same
#     number means less KV here.  Size it, don't copy it:
#       util >= (weights + non_kv + act_head + KV_needed) / total
#   LK_GPU_PREFILL_SUB_M      <- super-chunk (sglang SUB_M)
#
# --max-model-len mirrors the reference's --max-total-tokens (262144): the
# context a request may occupy. The reference reaches it with a host KV tier,
# not with device memory (hicache-ratio 4 keeps host pages = 4 x device pages;
# the qwen3.8 scripts instead offload QSA KV with --qsa-kv-offload-host-size 8),
# LK_GPU_PREFILL_ENGINE=cutlass, taken verbatim from the base recipe: the flashinfer
# SM12x tier combines its top-k rows with an unguarded fp32 atomic_add, so a prompt
# is not byte-reproducible across launches (33 of 1024 rows moved at top_k 10); cutlass
# combines in a fixed order.  The env chain takes no comment lines -- a line ending in
# `\` joins the next one, and a `#` on such a line silently truncates the command.
# LK_GPU_PREFILL_QUANT is the one precision knob (lsglang 1.7.5); it replaces
# the retired LK_GPU_PREFILL_SM120_W4A4, which now aborts the boot.
#
# --gpu-memory-utilization 0.95 (was 0.82).  Same account as the plain mirror plus
# speculation: the draft adds one full_attention layer of KV (~0.25 GiB at 262144) and its
# propose materializes [tokens, hidden] in fp32 (v1/worker/gpu/model_runner.py:1088-1096),
# so act_head is ~1.2 GiB above the plain mirror's 2.83.  0.95 is the value measured on the
# plain mirror; this mirror's own [vram] boot line is the authority -- if it refuses 262144,
# recompute util from its own numbers (formula above) instead of guessing.

#
# The port is a literal, not an env-with-default: an overridable port hides which
# instance actually owns it.  8072, not the reference's 8070, because 8070 is held
# by the lsglang production instance on this box -- the same deviation
# serve_dsv41_tp2_5060ti.sh and serve_0731_dspark_tp2_5060ti.sh already record.


export PATH="/home/guqiong/.conda/envs/Lvllm/bin:$PATH"
LOG=/tmp/opencode/serve_logs/lvllm_serve_qwen38_mtp_tp2_5060ti_164k.log
mkdir -p /tmp/opencode/serve_logs
echo "===== $(date "+%F %T") launch pid=$$ =====" >> "$LOG"
if [ -t 1 ]; then
    exec > >(tee -a "$LOG") 2>&1
else
    exec >> "$LOG" 2>&1
fi

CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=1,2 \
LK_MOE_HYBRID_ENABLED=1 \
LK_THREADS=48 \
OMP_NUM_THREADS=1 \
LK_THREAD_BINDING=NUMA_NODE \
LK_GPU_PREFILL_MIN_TOKENS=1024 \
LK_GPU_PREFILL_ENGINE=cutlass \
LK_GPU_PREFILL_QUANT=w4a4 \
LK_GPU_PREFILL_SUB_M=32768 \
LK_GPU_PREFILL_D_SLOTS=16384 \
LK_NUMA_INTERLEAVE=1 \
LK_POWER_SAVING=1 \
LK_GPU_RESIDENT_MOE_LAYERS="" \
LK_GPU_RESIDENT_MOE_LAYERS_SPEC="" \
LK_POOL_SLOTS=16 \
VLLM_SERVER_DEV_MODE=1 \
FLASHINFER_DISABLE_VERSION_CHECK=1 \
vllm serve ~/Models/Qwen3.8-Flash-Next-NVFP4-W4A16-ATTN-FP8-MTP-NVFP4 \
  --served-model-name Qwen3.8-Flash-Next-NVFP4 \
  --host 0.0.0.0 \
  --port 8072 \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --max-num-seqs 2 \
  --max-num-batched-tokens 1024 \
  --max-model-len 164000 \
  --disable-extensible-kv-cache \
  --gpu-memory-utilization 0.95 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "mode": "VLLM_COMPILE"}' \
  --dtype bfloat16 \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"thinking": true, "reasoning_effort": "medium"}' \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
