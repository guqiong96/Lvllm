#!/usr/bin/env bash
# qwen36_mtp_tp2_5060ti — lvllm mirror of launch/sglang_serve_qwen36_mtp_tp2_5060ti.sh (lsglang 1.7.5).
#
# Flags are the vLLM spellings of the sglang reference knobs; budgets are
# copied verbatim.
#
# --max-model-len mirrors the reference's 262144 context via a host
# KV tier; LK_GPU_PREFILL_QUANT is the one precision knob.

#
# PORT defaults to this box's 5060 Ti port (8072), not the reference's 8070: the
# literal 8070 is the 3090 pair's. Record any override.


export PATH="/home/guqiong/.conda/envs/Lvllm/bin:$PATH"
LOG=/tmp/opencode/serve_logs/lvllm_serve_qwen36_mtp_tp2_5060ti.log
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
LK_GPU_PREFILL_ENGINE=flashinfer \
LK_GPU_PREFILL_QUANT=w4a4 \
LK_GPU_PREFILL_SUB_M=32768 \
LK_GPU_PREFILL_D_SLOTS=16384 \
LK_NUMA_INTERLEAVE=1 \
LK_POWER_SAVING=1 \
LK_GPU_RESIDENT_MOE_LAYERS=0-1,33-34 \
LK_POOL_SLOTS=128 \
VLLM_SERVER_DEV_MODE=1 \
FLASHINFER_DISABLE_VERSION_CHECK=1 \
vllm serve ~/Models/Qwen3.6-35B-A3B-NVFP4 \
  --served-model-name Qwen3.6-35B-A3B-NVFP4 \
  --host 0.0.0.0 \
  --port "${PORT:-8072}" \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --max-num-seqs 2 \
  --max-num-batched-tokens 4096 \
  --max-model-len=-1 \
  --kv-cache-dtype fp8_e4m3 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "mode": "VLLM_COMPILE"}' \
  --dtype bfloat16 \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
