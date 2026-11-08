#!/usr/bin/env bash
# Qwen3.8-Flash-Next (NVFP4) · 2× RTX 5060 Ti (SM120), TP2 — launch only.
#
# Launch script for official tests (memory/coord/templates/test-request.md):
# this file STARTS the service and nothing else. The operator stays
# responsible for setsid + reporting PID/PORT/LOG; tests live in
# benchmarks/ and never call this script.
#
# Envelope reference (lsglang, same cards, 2026-11-02 log):
#   KV 168064 tokens (262144 requested, profiler-clamped), 1.92 GB/card bf16,
#   chunked_prefill_size 1024, max_prefill_tokens 16384, SUB_M 32768,
#   max_running_requests 2, mem_fraction_static 0.80.
#
# lvllm mapping (memory/shared/launch.md §2/§3):
#   --max-num-seqs 2                  <- --max-running-requests 2
#   --max-num-batched-tokens 1024     <- --chunked-prefill-size 1024 (inner)
#   LK_GPU_PREFILL_SUB_M 32768        <- super-chunk CAP (two-layer budget)
#   --max-model-len / KV budget       <- see KV_MODE below
#
# KV_MODE:
#   measure (default) -> no --kv-cache-memory-bytes; vLLM sizes KV from
#                        --gpu-memory-utilization. Use once to record the real
#                        free-VRAM / KV-token envelope on this card pair.
#   pin               -> lock KV_BYTES and a MAX_MODEL_LEN that fits it.
# Measured (2026-11-06 11:35 boot, TP2, per GPU): 2.32 GiB for 168064 tokens
# => 14823 B/token. lsglang on the same cards: 12267 B/token (1.92 GB).
# vLLM refuses max_model_len > KV token capacity (lsglang allows context_len
# 262144 with KV 168064), so pin mode records that deviation explicitly.
KV_MODE=${KV_MODE:-measure}
# Set PROFILER_DIR to expose /start_profile (torch profiler) for speed gates.
PROFILER_DIR=${PROFILER_DIR:-}
KV_BYTES=${KV_BYTES:-2061584302}   # 1.92 GiB = lsglang's byte envelope
MAX_MODEL_LEN=${MAX_MODEL_LEN:-168064}

CUDA_DEVICE_ORDER=PCI_BUS_ID \
GLIBC_TUNABLES=glibc.malloc.thp_enabled=0 \
GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo \
CUDA_VISIBLE_DEVICES=GPU-2c894ff5-ba60-ca60-e698-90e4d0c9896a,GPU-3b3eb6d3-16a4-b94d-ab27-84582b47c1b4 \
LK_MOE_HYBRID_ENABLED=1 \
LK_THREADS=48 \
OMP_NUM_THREADS=1 \
LK_THREAD_BINDING=NUMA_NODE \
LK_GPU_PREFETCH_WINDOW=1 \
LK_GPU_PREFILL_MIN_TOKENS=1024 \
LK_GPU_PREFILL_ENGINE=flashinfer \
LK_GPU_PREFILL_SM120_W4A4=1 \
LK_GPU_PREFILL_SUB_M=${LK_GPU_PREFILL_SUB_M:-32768} \
LK_GPU_PREFILL_D_SLOTS=16384 \
LK_NUMA_INTERLEAVE=1 \
LK_POWER_SAVING=1 \
LK_GPU_RESIDENT_MOE_LAYERS="" \
LK_GPU_RESIDENT_MOE_LAYERS_SPEC="" \
LK_POOL_SLOTS=48 \
FLASHINFER_DISABLE_VERSION_CHECK=1 \
VLLM_SERVER_DEV_MODE=1 \
VLLM_PLE_CPU_OFFLOAD=1 \
VLLM_USE_V2_MODEL_RUNNER=1 \
exec /home/guqiong/.conda/envs/Lvllm/bin/vllm serve \
  ~/Models/Qwen3.8-Flash-Next-NVFP4-W4A16-ATTN-FP8-MTP-NVFP4 \
  --host 0.0.0.0 \
  --port 8072 \
  --tensor-parallel-size 2 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization 0.95 \
  $([ "$KV_MODE" = pin ] && echo --kv-cache-memory-bytes "$KV_BYTES") \
  --trust-remote-code \
  --tokenizer-mode auto \
  --served-model-name Qwen3.8-Flash-Next-NVFP4 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","mode":"VLLM_COMPILE"}' \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-num-batched-tokens 1024 \
  --dtype bfloat16 \
  --max-num-seqs 2 \
  $([ -n "$PROFILER_DIR" ] && echo --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$PROFILER_DIR\"}") \
  --enable-auto-tool-choice \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_xml \
  --default-chat-template-kwargs '{"enable_thinking": false}'
