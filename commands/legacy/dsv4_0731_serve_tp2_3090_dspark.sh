#!/usr/bin/env bash
# DeepSeek-V4-Flash (0731) · 2× RTX 3090 (SM86), TP2, DSPARK — launch only.
#
# Envelope reference (lsglang 1.7.3, same cards):
#   launch/sglang_serve_0731_dspark_tp2_3090.sh
#   mem_fraction_static 0.90, max-total-tokens 262144, chunked-prefill 1024,
#   SUB_M 16384, D_SLOTS 16384, WAVE_EXPERTS 128, POOL_SLOTS 24, DSPARK 5,
#   speculative-attention-mode decode, prefill CUDA graph disabled.
#
# lvllm mapping (memory/shared/launch.md §2):
#   --max-num-seqs 2                 <- --max-running-requests 2
#   --max-num-batched-tokens 1024    <- --chunked-prefill-size 1024 (inner)
#   LK_GPU_PREFILL_SUB_M 16384       <- super-chunk CAP (two-layer budget)
#   --gpu-memory-utilization 0.90    <- mem-fraction-static 0.90
#   --max-model-len / KV budget      <- vLLM refuses max_model_len > KV tokens,
#                                       so the context follows the measured KV
#                                       capacity instead of sglang's 262144 cap.
#
# Launch-only. Tests live in benchmarks/; the operator owns setsid + PID/PORT/LOG.
KV_MODE=${KV_MODE:-measure}
PROFILER_DIR=${PROFILER_DIR:-}
KV_BYTES=${KV_BYTES:-}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}
LOG=${LOG:-/tmp/opencode/serve_logs/vllm_0731_dspark_tp2_3090.log}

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
LK_GPU_PREFILL_SUB_M=${LK_GPU_PREFILL_SUB_M:-16384} \
LK_GPU_PREFILL_D_SLOTS=16384 \
LK_GPU_PREFILL_WAVE_EXPERTS=${LK_GPU_PREFILL_WAVE_EXPERTS:-128} \
LK_NUMA_INTERLEAVE=1 \
LK_POWER_SAVING=1 \
LK_GPU_RESIDENT_MOE_LAYERS="" \
LK_GPU_RESIDENT_MOE_LAYERS_SPEC="" \
LK_POOL_SLOTS=${LK_POOL_SLOTS:-24} \
VLLM_SERVER_DEV_MODE=1 \
exec /home/guqiong/.conda/envs/Lvllm/bin/vllm serve \
  ~/Downloads/DeepSeek-V4-Flash-0731 \
  --host 0.0.0.0 \
  --port 8070 \
  --tensor-parallel-size 2 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization 0.90 \
  $([ "$KV_MODE" = pin ] && [ -n "$KV_BYTES" ] && echo --kv-cache-memory-bytes "$KV_BYTES") \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 2 \
  --dtype bfloat16 \
  --kv-cache-dtype fp8_ds_mla \
  --tokenizer-mode deepseek_v4 \
  --tool-call-parser deepseek_v4 \
  --reasoning-parser deepseek_v4 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","mode":"VLLM_COMPILE"}' \
  --enable-prefix-caching --enable-chunked-prefill \
  --enable-auto-tool-choice --trust-remote-code \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic"}' \
  --disable-custom-all-reduce \
  --served-model-name DeepSeek-V4-Flash-0731 \
  $([ -n "$PROFILER_DIR" ] && echo --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$PROFILER_DIR\"}")
