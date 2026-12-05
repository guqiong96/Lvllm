#!/usr/bin/env bash
# 0731_dspark_tp2_5060ti — lvllm mirror of launch/sglang_serve_0731_dspark_tp2_5060ti.sh (lsglang 1.7.5).
#
# Flags are the vLLM spellings of the sglang reference knobs; budgets are
# copied verbatim.
#
# --max-model-len mirrors the reference's 262144 context via a host
# KV tier; LK_GPU_PREFILL_QUANT is the one precision knob.

#
# PORT defaults to the reference port; override only when another instance
# holds it, and record the deviation.


export PATH="/home/guqiong/.conda/envs/Lvllm/bin:$PATH"
LOG=/tmp/opencode/serve_logs/lvllm_serve_0731_dspark_tp2_5060ti.log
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
LK_GPU_PREFILL_SUB_M=16384 \
LK_GPU_PREFILL_D_SLOTS=16384 \
LK_GPU_PREFILL_WAVE_EXPERTS=128 \
LK_NUMA_INTERLEAVE=1 \
LK_POWER_SAVING=1 \
LK_GPU_RESIDENT_MOE_LAYERS="" \
LK_GPU_RESIDENT_MOE_LAYERS_SPEC="" \
LK_POOL_SLOTS=12 \
VLLM_SERVER_DEV_MODE=1 \
FLASHINFER_DISABLE_VERSION_CHECK=1 \
vllm serve ~/Downloads/DeepSeek-V4-Flash-0731 \
  --served-model-name DeepSeek-V4-Flash-0731 \
  --host 0.0.0.0 \
  --port "${PORT:-8072}" \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --max-num-seqs 2 \
  --max-num-batched-tokens 1024 \
  --max-model-len 262144 \
  --gpu-memory-utilization 0.92 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "mode": "VLLM_COMPILE"}' \
  --dtype bfloat16 \
  --kv-cache-dtype fp8_ds_mla \
  --tokenizer-mode deepseek_v4 \
  --tool-call-parser deepseek_v4 \
  --reasoning-parser deepseek_v4 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --speculative-config '{"method": "dspark", "num_speculative_tokens": 5, "draft_sample_method": "probabilistic"}'
