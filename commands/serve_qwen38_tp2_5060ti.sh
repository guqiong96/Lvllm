#!/usr/bin/env bash
# qwen38_tp2_5060ti — lvllm mirror of launch/sglang_serve_qwen38_tp2_5060ti.sh (lsglang 1.7.5).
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
# LK_GPU_PREFILL_QUANT is the one precision knob (lsglang 1.7.5); it replaces
# the retired LK_GPU_PREFILL_SM120_W4A4, which now aborts the boot.
#
# --gpu-memory-utilization 0.95 (was 0.80).  Measured per rank on 2x5060Ti, 2026-11-14:
# weights 5.58 + non_kv 1.18 + act_head 2.83 + KV_needed 3.44 = 13.03 of 15.52 GiB, so the
# floor is util 0.84.  At 0.80 the boot refused 262144 (KV 2.51 GiB < 3.44) while 2.60 GiB
# sat idle outside the budget.  0.95 booted 262144 (KV 4.84 GiB / 308,056 tokens) and ran a
# 250K prefill in 105.6 s (2367 t/s); real transient peak-minus-alloc 1.84 GiB.  Both halves
# are needed: without the PLE windowed pass running under a plan, a 625 MiB contiguous
# request OOMs the first wide step at 0.95 (4.00 GiB reserved-but-unallocated).
# memory/topics/vram.md

#
# The port is a literal, not an env-with-default: an overridable port hides which
# instance actually owns it.  8072, not the reference's 8070, because 8070 is held
# by the lsglang production instance on this box -- the same deviation
# serve_dsv41_tp2_5060ti.sh and serve_0731_dspark_tp2_5060ti.sh already record.


export PATH="/home/guqiong/.conda/envs/Lvllm/bin:$PATH"
LOG=/tmp/opencode/serve_logs/lvllm_serve_qwen38_tp2_5060ti.log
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
LK_GPU_PREFETCH_WINDOW=1 \
LK_GPU_PREFILL_MIN_TOKENS=1024 \
LK_GPU_PREFILL_ENGINE=flashinfer \
LK_GPU_PREFILL_QUANT=w4a4 \
LK_GPU_PREFILL_SUB_M=32768 \
LK_GPU_PREFILL_D_SLOTS=16384 \
LK_NUMA_INTERLEAVE=1 \
LK_POWER_SAVING=1 \
LK_GPU_RESIDENT_MOE_LAYERS="" \
LK_GPU_RESIDENT_MOE_LAYERS_SPEC="" \
LK_GPU_RESIDENT_MOE_LAYERS_MTP=0 \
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
  --max-model-len 262144 \
  --gpu-memory-utilization 0.95 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "mode": "VLLM_COMPILE"}' \
  --dtype bfloat16 \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"thinking": true, "reasoning_effort": "medium"}'
