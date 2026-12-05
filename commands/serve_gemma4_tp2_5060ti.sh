#!/usr/bin/env bash
# gemma4_tp2_5060ti — lvllm mirror of launch/sglang_serve_gemma4_tp2_5060ti.sh (lsglang 1.7.5).
#
# The reference sizes KV by tokens (--max-total-tokens 262144); lvllm has no
# token-count knob, so --max-model-len carries the same number for now.
#
# Mapped: sleep-on-idle -> --enable-sleep-mode, cuda-graph-backend-prefill
# disabled -> FULL_DECODE_ONLY, moe-runner-backend -> the default LK_Moe path.
#
# Unmapped: --warmups prefill_shapes, --disable-shared-experts-fusion, and the
# two "auto" parsers, which have no lvllm spelling.

export PATH="/home/guqiong/.conda/envs/Lvllm/bin:$PATH"
LOG=/tmp/opencode/serve_logs/lvllm_serve_gemma4_tp2_5060ti.log
mkdir -p /tmp/opencode/serve_logs
echo "===== $(date "+%F %T") launch pid=$$ =====" >> "$LOG"
if [ -t 1 ]; then
    exec > >(tee -a "$LOG") 2>&1
else
    exec >> "$LOG" 2>&1
fi

# site-packages carries its own lk_moe, so say which one this engine got.
/home/guqiong/.conda/envs/Lvllm/bin/python -c "import lk_moe; print('[launch] lk_moe:', lk_moe.__file__); print('[launch] so:', sorted({f.split()[-1] for f in open('/proc/self/maps') if '_lk_moe_C' in f}))" >> "$LOG" 2>&1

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
LK_GPU_RESIDENT_MOE_LAYERS=0-1 \
LK_POOL_SLOTS=128 \
VLLM_SERVER_DEV_MODE=1 \
FLASHINFER_DISABLE_VERSION_CHECK=1 \
vllm serve ~/Models/Gemma-4-26B-A4B-NVFP4 \
  --served-model-name Gemma-4-26B-A4B-NVFP4 \
  --host 0.0.0.0 \
  --port 8070 \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --max-num-seqs 2 \
  --max-num-batched-tokens 4096 \
  --max-model-len 262144 \
  --kv-cache-dtype fp8_e4m3 \
  --gpu-memory-utilization 0.90 \
  --enable-sleep-mode \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "mode": "VLLM_COMPILE"}' \
  --dtype bfloat16
