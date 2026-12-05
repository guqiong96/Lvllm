#!/usr/bin/env bash
# Qwen3.8-Flash-Next (NVFP4) · 2× RTX 5060 Ti (SM120), TP2 — launch only.
#
# This file STARTS the service and nothing else; the operator owns setsid
# and PID/PORT/LOG reporting; tests live in benchmarks/.
#
# KV_MODE=measure lets vLLM size KV from --gpu-memory-utilization; pin locks
# KV_BYTES. vLLM refuses max_model_len beyond KV capacity: pin must fit it.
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
