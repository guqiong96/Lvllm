#!/usr/bin/env bash
# k3micro_tp2_5060ti — lvllm mirror of launch/sglang_serve_k3micro_tp2_5060ti.sh (lsglang 1.7.5).
#
# Kimi-K3 micro: 4 real MoE layers (paired-4:8 nvfp4). Its numbers are not
# accuracy numbers. The tree lives in the model's own repo (see next block).
#
# The weights are generated: lsglang tools/make_micro_config.py writes
# ~/Downloads/models/k3_micro4, which this script only reads.
#
# Unmapped: SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND, SGLANG_SKIP_P2P_CHECK,
# the two "auto" parsers, --disable-shared-experts-fusion and --warmups.

export PATH="/home/guqiong/.conda/envs/Lvllm/bin:$PATH"
LOG=/tmp/opencode/serve_logs/lvllm_serve_k3micro_tp2_5060ti.log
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
LK_GPU_PREFILL_SUB_M=8192 \
LK_GPU_PREFILL_D_SLOTS=16384 \
LK_GPU_PREFILL_WAVE_EXPERTS=64 \
LK_NUMA_INTERLEAVE=1 \
LK_POWER_SAVING=1 \
LK_GPU_RESIDENT_MOE_LAYERS="" \
LK_POOL_SLOTS=64 \
VLLM_SERVER_DEV_MODE=1 \
FLASHINFER_DISABLE_VERSION_CHECK=1 \
vllm serve ~/Downloads/models/k3_micro4 \
  --served-model-name Kimi-K3-micro \
  --host 0.0.0.0 \
  --port 8072 \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --max-num-seqs 2 \
  --max-num-batched-tokens 1024 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.88 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "mode": "VLLM_COMPILE"}' \
  --dtype bfloat16
