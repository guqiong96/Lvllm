#!/usr/bin/env bash
# qwen4_35b_a3b_nvfp4_dflash2_tp2_5060ti - lvllm mirror of launch/sglang_serve_qwen4_35b_a3b_nvfp4_dflash2_tp2_5060ti.sh
# Same target, DFlash2 draft instead of the built-in MTP head.
#
# Flags and budgets mirror the sglang reference, except util: vLLM counts
# activations inside the budget; same number = less KV. Size, don't copy.
#
# --max-model-len=-1 auto-fits: measured KV 927,107 tokens (7.98 GiB) at the
# fitted 925,056-token context on 2x5060 Ti, gate ppl 10.723.
#
# 0.95, not the reference's 0.80: the measured floor is 0.84, and it holds
# only with the PLE windowed pass -- without it a wide step OOMs at 0.95.

#
# The port is a literal, not an env-with-default: an overridable port hides
# which instance owns it. 8072 here because 8070 is held on this box.
#
# num_speculative_tokens is the reference's block size 8 minus its anchor.
# The draft is dense -- its 81 tensors hold no experts.
#
# So it has no resident layer number, and the reference's
# draft-kv-cache-dtype and block-verification flags have no lvllm key.


LOG=/tmp/opencode/serve_logs/lvllm_serve_qwen4_35b_a3b_nvfp4_dflash2_tp2_5060ti.log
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
LK_GPU_RESIDENT_MOE_LAYERS="" \
LK_POOL_SLOTS=16 \
VLLM_SERVER_DEV_MODE=1 \
FLASHINFER_DISABLE_VERSION_CHECK=1 \
vllm serve ~/Models/Qwen4-35B-A3B-NVFP4 \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 0.0.0.0 \
  --port 8072 \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --max-num-seqs 2 \
  --max-num-batched-tokens 1024 \
  --max-model-len=-1 \
  --gpu-memory-utilization 0.95 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --kv-cache-dtype fp8_e4m3 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "mode": "VLLM_COMPILE"}' \
  --dtype bfloat16 \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --speculative-config '{"method": "dflash", "model": "/home/guqiong/Models/Qwen4-35B-A3B-Dflash2", "num_speculative_tokens": 7}'
