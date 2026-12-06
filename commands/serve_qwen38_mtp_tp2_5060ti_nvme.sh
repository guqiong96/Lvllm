#!/usr/bin/env bash
# qwen38_mtp_tp2_5060ti_nvme — lvllm mirror of launch/sglang_serve_qwen38_mtp_tp2_5060ti_nvme.sh.
#
# --max-model-len=-1 auto-fits: KV 167,689 tokens, fitted 166,400 context, gate ppl 10.980.
#
# PLE rows are served from the checkpoint shards here, so the reference's NVMe
# budget knobs have nothing to size; the reference spills a raw table file.
#
# KV is pinned in bytes, not by a fraction: --kv-cache-memory-bytes replaces
# --gpu-memory-utilization, which vLLM ignores once the byte count is given.
#
# 2952790016 B = 2.75 GiB per GPU held 166,562 tokens on this card pair; the
# 262144-token context the plain mirror asks for needs 3.98 GiB and does not fit.

export PATH="/home/guqiong/.conda/envs/Lvllm/bin:$PATH"
LOG=/tmp/opencode/serve_logs/lvllm_serve_qwen38_mtp_tp2_5060ti_nvme.log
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
LK_GPU_RESIDENT_MOE_LAYERS="" \
LK_GPU_RESIDENT_MOE_LAYERS_SPEC="" \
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
  --max-model-len=-1 \
  --kv-cache-memory-bytes 2952790016 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "mode": "VLLM_COMPILE"}' \
  --engram-config '{"disk_offload": true}' \
  --dtype bfloat16 \
  --quantization fp8 \
  --mamba-cache-dtype auto \
  --kv-cache-dtype auto \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"thinking": true, "reasoning_effort": "medium"}' \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
