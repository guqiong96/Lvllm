#!/usr/bin/env bash
# qwen38_mtp_tp2_3090 — lvllm mirror of launch/sglang_serve_qwen38_mtp_tp2_3090.sh (lsglang 1.7.3).
#
# LK_* and the serve budgets are copied verbatim from the sglang
# script; the flags below are vLLM spellings of the same knobs
# (memory/shared/launch.md §2):
#   --max-num-seqs            <- --max-running-requests
#   --max-num-batched-tokens  <- --chunked-prefill-size
#   --gpu-memory-utilization  <- --mem-fraction-static
#   LK_GPU_PREFILL_SUB_M      <- super-chunk (sglang SUB_M)
# --max-model-len is min(the reference's --max-total-tokens, the model's own
# max_position_embeddings): vLLM rejects a context above the model's limit, and
# Qwen3.8 declares 262144 positions while the reference pools 524288 tokens.
# vLLM's auto-fit (-1)
# asks for the model's native max, which does not fit at this mem fraction
# (2026-11-12: DeepSeek-V4-Flash 0731 and DeepSeek-V4.1 both refused to start).

export PATH="/home/guqiong/.conda/envs/Lvllm/bin:$PATH"
LOG=/tmp/opencode/serve_logs/lvllm_serve_qwen38_mtp_tp2_3090.log
mkdir -p /tmp/opencode/serve_logs
echo "===== $(date "+%F %T") launch pid=$$ =====" >> "$LOG"
if [ -t 1 ]; then
    exec > >(tee -a "$LOG") 2>&1
else
    exec >> "$LOG" 2>&1
fi

CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=GPU-4701d9c6-8f03-9546-5a4d-deba1de12d52,GPU-09d9860e-6f64-fca8-c635-ad1b2b30cfb7 \
LK_MOE_HYBRID_ENABLED=1 \
LK_THREADS=48 \
OMP_NUM_THREADS=1 \
LK_THREAD_BINDING=NUMA_NODE \
LK_GPU_PREFETCH_WINDOW=1 \
LK_GPU_PREFILL_MIN_TOKENS=1024 \
LK_GPU_PREFILL_ENGINE=cutlass \
LK_GPU_PREFILL_WAVE_EXPERTS=128 \
LK_GPU_PREFILL_SUB_M=32768 \
LK_GPU_PREFILL_D_SLOTS=16384 \
LK_NUMA_INTERLEAVE=1 \
LK_POWER_SAVING=1 \
LK_GPU_RESIDENT_MOE_LAYERS="" \
LK_GPU_RESIDENT_MOE_LAYERS_SPEC="" \
LK_GPU_RESIDENT_MOE_LAYERS_MTP=0 \
LK_POOL_SLOTS=69 \
LK_POOL_LOG=0 \
VLLM_SERVER_DEV_MODE=1 \
FLASHINFER_DISABLE_VERSION_CHECK=1 \
/home/guqiong/.conda/envs/Lvllm/bin/vllm serve ~/Models/Qwen3.8-Flash-Next-NVFP4-W4A16-ATTN-FP8-MTP-NVFP4 \
  --served-model-name Qwen3.8-Flash-Next-NVFP4 \
  --host 0.0.0.0 \
  --port "${PORT:-8070}" \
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
  --default-chat-template-kwargs '{"thinking": true, "reasoning_effort": "medium"}' \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
