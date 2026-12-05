#!/usr/bin/env bash
# qwen38_mtp_tp2_5060ti_164k - the MTP mirror at the context this card holds.
#
# The context stays under the measured 166,400-token ceiling for MTP here, and the
# extensible KV tier is off because it profiles graph cost as zero.
#
# Flag spellings follow vLLM, and --gpu-memory-utilization is NOT sglang's
# --mem-fraction-static: size it from this card, do not copy the number.
#
# LK_GPU_PREFILL_ENGINE=cutlass combines top-k rows in a fixed order, so a prompt
# is reproducible across launches; the flashinfer SM12x tier does not.
#
# The env chain takes no comment lines: a line ending in `\` joins the next one,
# so a `#` on such a line silently truncates the command.

#
# The port is a literal, not an env-with-default: an overridable port hides which
# instance owns it. 8072 because 8070 belongs to the lsglang instance on this box.


export PATH="/home/guqiong/.conda/envs/Lvllm/bin:$PATH"
LOG=/tmp/opencode/serve_logs/lvllm_serve_qwen38_mtp_tp2_5060ti_164k.log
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
  --max-model-len 164000 \
  --disable-extensible-kv-cache \
  --gpu-memory-utilization 0.95 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "mode": "VLLM_COMPILE"}' \
  --dtype bfloat16 \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"thinking": true, "reasoning_effort": "medium"}' \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
