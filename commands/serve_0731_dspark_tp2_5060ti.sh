#!/usr/bin/env bash
# 0731_dspark_tp2_5060ti — lvllm mirror of launch/sglang_serve_0731_dspark_tp2_5060ti.sh (lsglang 1.7.5).
#
# LK_* and the serve budgets are copied verbatim from the sglang
# script; the flags below are vLLM spellings of the same knobs
# (memory/shared/launch.md §2):
#   --max-num-seqs            <- --max-running-requests
#   --max-num-batched-tokens  <- --chunked-prefill-size
#   --gpu-memory-utilization  <- --mem-fraction-static
#   LK_GPU_PREFILL_SUB_M      <- super-chunk (sglang SUB_M)
#
# --max-model-len mirrors the reference's --max-total-tokens (262144): the
# context a request may occupy. The reference reaches it with a host KV tier,
# not with device memory (hicache-ratio 4 keeps host pages = 4 x device pages;
# the qwen3.8 scripts instead offload QSA KV with --qsa-kv-offload-host-size 8),
# LK_GPU_PREFILL_QUANT is the one precision knob (lsglang 1.7.5); it replaces
# the retired LK_GPU_PREFILL_SM120_W4A4, which now aborts the boot.

#
# PORT defaults to the reference port; override it only when another
# instance holds that port, and record the deviation (the script itself stays
# byte-identical to launch/sglang_serve_0731_dspark_5060ti.sh otherwise).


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
