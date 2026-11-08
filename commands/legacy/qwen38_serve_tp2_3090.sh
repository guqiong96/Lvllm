#!/usr/bin/env bash
# Qwen3.8-Flash-Next (NVFP4) · 2× RTX 3090 (SM86), TP2 — launch only.
#
# Envelope reference (lsglang 1.7.3, same cards):
#   launch/sglang_serve_qwen38_tp2_3090.sh
#   mem_fraction_static 0.95, max-total-tokens 262144, chunked-prefill 1024,
#   SUB_M 65536, D_SLOTS 16384, POOL_SLOTS 69, PLE offload (pinned),
#   prefill CUDA graph disabled.
#
# lvllm mapping (memory/shared/launch.md §2):
#   --max-num-seqs 2                <- --max-running-requests 2
#   --max-num-batched-tokens 1024   <- --chunked-prefill-size 1024 (inner)
#   LK_GPU_PREFILL_SUB_M 65536      <- super-chunk CAP
#   --gpu-memory-utilization 0.95   <- mem-fraction-static 0.95
#
# KV_MODE: measure (default) lets vLLM size KV; pin locks KV_BYTES.
# Launch-only; the operator owns setsid + PID/PORT/LOG.
KV_MODE=${KV_MODE:-measure}
PROFILER_DIR=${PROFILER_DIR:-}
KV_BYTES=${KV_BYTES:-2061584302}   # 1.92 GiB = lsglang's byte envelope
MAX_MODEL_LEN=${MAX_MODEL_LEN:-168064}
LOG=${LOG:-/tmp/opencode/serve_logs/vllm_qwen38_tp2_3090.log}

mkdir -p "$(dirname "$LOG")" /tmp/opencode
echo "===== $(date '+%F %T') launch pid=$$ =====" >> "$LOG"
if [ -t 1 ]; then exec > >(tee -a "$LOG") 2>&1; else exec >> "$LOG" 2>&1; fi

CUDA_DEVICE_ORDER=PCI_BUS_ID \
GLIBC_TUNABLES=glibc.malloc.thp_enabled=0 \
GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo \
CUDA_VISIBLE_DEVICES=0,3 \
FLASHINFER_DISABLE_VERSION_CHECK=1 \
LK_MOE_HYBRID_ENABLED=1 \
LK_THREADS=48 \
OMP_NUM_THREADS=1 \
LK_THREAD_BINDING=NUMA_NODE \
LK_GPU_PREFETCH_WINDOW=1 \
LK_GPU_PREFILL_MIN_TOKENS=${LK_GPU_PREFILL_MIN_TOKENS:-1024} \
LK_GPU_PREFILL_ENGINE=${LK_GPU_PREFILL_ENGINE:-cutlass} \
LK_GPU_PREFILL_SUB_M=${LK_GPU_PREFILL_SUB_M:-65536} \
LK_GPU_PREFILL_D_SLOTS=${LK_GPU_PREFILL_D_SLOTS:-16384} \
LK_NUMA_INTERLEAVE=1 \
LK_POWER_SAVING=1 \
LK_GPU_RESIDENT_MOE_LAYERS="" \
LK_GPU_RESIDENT_MOE_LAYERS_SPEC="" \
LK_POOL_SLOTS=${LK_POOL_SLOTS:-69} \
VLLM_SERVER_DEV_MODE=1 \
VLLM_PLE_CPU_OFFLOAD=1 \
VLLM_USE_V2_MODEL_RUNNER=1 \
exec /home/guqiong/.conda/envs/Lvllm/bin/vllm serve \
  ~/Models/Qwen3.8-Flash-Next-NVFP4-W4A16-ATTN-FP8-MTP-NVFP4 \
  --host 0.0.0.0 \
  --port 8070 \
  --tensor-parallel-size 2 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization 0.95 \
  $([ "$KV_MODE" = pin ] && echo --kv-cache-memory-bytes "$KV_BYTES") \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 2 \
  --dtype bfloat16 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","mode":"VLLM_COMPILE"}' \
  --enable-prefix-caching --enable-chunked-prefill \
  --enable-auto-tool-choice --trust-remote-code \
  --served-model-name Qwen3.8-Flash-Next-NVFP4 \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_xml \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  $([ -n "$PROFILER_DIR" ] && echo --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$PROFILER_DIR\"}")
