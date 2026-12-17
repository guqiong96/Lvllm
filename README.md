# LvLLM

**LvLLM = [vLLM](https://github.com/vllm-project/vllm) + [lk_moe](https://pypi.org/project/lk-moe/)**,
plus **SM80/86/89 adaptation** and **SM120 tuning/fixes** for popular new models
(DeepSeek-V4/V4.1, Qwen3.8, GLM-5.3, …).

- **lk_moe** is the CPU+GPU hybrid, NUMA-aware MoE engine (pip-installable); vLLM provides the GPU
  path. LvLLM is lk_moe's integration into vLLM **plus** the low-arch (SM80/86/89) bring-up and
  SM120 fixes for these models.
- **Fully optional**: with `LK_MOE_HYBRID_ENABLED=0` it behaves exactly like stock vLLM.

---

## Model support

| Model | SM80 | SM86 | SM89 | SM90 | SM100 | SM120 | spec-decode |
|-------|------|------|------|------|-------|-------|-------------|
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | ✅ new | ✅ new | ✅ new | ✅ native | ✅ native | ✅ fixed | ✅ dspark |
| [DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) | ✅ new | ✅ new | ✅ new | ✅ native | ✅ native | ✅ native | ✅ dspark |
| [Qwen3.8-Flash-Next](https://huggingface.co/lovedheart/Qwen3.8-Flash-Next-NVFP4-W4A16-ATTN-FP8-MTP-NVFP4) | ✅ new | ✅ new | ✅ new | ✅ native | ✅ native | ✅ new | ✅ MTP |
| [GLM-5.3-Flash](https://huggingface.co/nvidia/GLM-5.3-Flash-NVFP4) | ✅ new | ✅ new | ✅ new | ✅ native | ✅ native | ✅ fixed | ✅ MTP |
| [Qwen4-35B-A3B-FP8](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8) | | ✅ | | | | ✅ | ✅ MTP |
| [Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | | ✅ | | | | ✅ | ✅ MTP |

`native` = upstream vLLM · `new` = support added by this Lvllm release · `fixed` = upstream path
corrected by this Lvllm release. Full per-model hardware tables, benchmarks and CLI:
**[`RELEASE_NOTES.md`](./RELEASE_NOTES.md)**.

### Previously verified (lk_moe hybrid) models

Original MOE models verified on vLLM's Qwen3 / GLM / MiniMax lines:

| Family | Models |
|---|---|
| Qwen3 | 3.6 / 3.5-35B-A3B, 3.5-122B-A10B, 3.5-397B-A17B, Coder-Next, Next-80B-A3B-Instruct, Coder-30B-A3B-Instruct, VL-30B-A3B-Instruct |
| GLM | GLM-5.2-NVFP4 [sm120], GLM-4.7(-Flash) / 4.6V |
| MiniMax | M3 / M2.7 / M2.5 / M2.1 |
| Others | gemma-4-26B-A4B-it, NVIDIA-Nemotron-3-Super-120B-A12B-BF16, Ornith-1.0-35B-FP8, Kimi k2.6 / k2.5 |

- Seamless integration with popular Hugging Face models
- High-throughput serving with various decoding algorithms, including *parallel sampling*, *beam search*, and more
- Tensor, pipeline, data, expert, and context parallelism for distributed inference
- Streaming outputs
- Generation of structured outputs using xgrammar or guidance
- Tool calling and reasoning parsers
- OpenAI-compatible API server, plus Anthropic Messages API and gRPC support
- Efficient multi-LoRA support for dense and MoE layers
- Support for NVIDIA GPUs, AMD GPUs, Intel GPUs, and x86/ARM/PowerPC CPUs. Additionally, diverse hardware plugins such as Google TPUs, Intel Gaudi, IBM Spyre, Huawei Ascend, Rebellions NPU, Apple Silicon, MetaX GPU, Iluvatar CoreX GPU, and more.
Unlisted original MOE models from the Qwen3 / GLM / MiniMax lines are theoretically supported,
pending testing.

---

## Benchmarks

Benchmark cells are intentionally left blank and will be filled in a later update.

| Model | SM120 TP2 (2× 5060 Ti) | SM86 TP2 (2× 3090) | Mixed TP4 (3090×2 + 5060 Ti×2) |
|-------|-------------------------|--------------------|--------------------------------|
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | | | |
| [DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) | | | |
| [Qwen3.8-Flash-Next](https://huggingface.co/lovedheart/Qwen3.8-Flash-Next-NVFP4-W4A16-ATTN-FP8-MTP-NVFP4) | | | |
| [GLM-5.3-Flash-NVFP4](https://huggingface.co/nvidia/GLM-5.3-Flash-NVFP4) | | | |
| [Qwen4-35B-A3B-FP8](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8) | | | |
| [Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | | | |
| [Gemma-4-26B-A4B-NVFP4](https://huggingface.co/nvidia/Gemma-4-26B-A4B-NVFP4) | | | |

### 2× RTX 5060 Ti (SM120, TP2)

| Model | GPU | Prefill 32K | Prefill 128K | Prefill 256K | Decode | Spec. decode | Command |
|-------|-----|-------------|--------------|--------------|--------|--------------|---------|
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 5060 Ti x2 | | | | | | [plain](commands/serve_dsv41_tp2_5060ti.sh) |
| [DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) | 5060 Ti x2 | | | | | | [DSPARK](commands/serve_0731_dspark_tp2_5060ti.sh) |
| [Qwen3.8-Flash-Next](https://huggingface.co/lovedheart/Qwen3.8-Flash-Next-NVFP4-W4A16-ATTN-FP8-MTP-NVFP4) | 5060 Ti x2 | | | | | | [plain](commands/serve_qwen38_tp2_5060ti.sh) |
| [Qwen4-35B-A3B-FP8](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8) | 5060 Ti x2 | | | | | | [FP8](commands/serve_qwen4_35b_a3b_fp8_tp2_5060ti.sh) · [NVMe](commands/serve_qwen4_35b_a3b_fp8_tp2_5060ti_nvme.sh) |
| [Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 5060 Ti x2 | | | | | | [NVFP4](commands/serve_qwen4_35b_a3b_nvfp4_tp2_5060ti.sh) · [NVMe](commands/serve_qwen4_35b_a3b_nvfp4_tp2_5060ti_nvme.sh) |
| [Gemma-4-26B-A4B-NVFP4](https://huggingface.co/nvidia/Gemma-4-26B-A4B-NVFP4) | 5060 Ti x2 | | | | | | [plain](commands/serve_gemma4_tp2_5060ti.sh) |

### 2× RTX 3090 (SM86, TP2)

| Model | GPU | Prefill 32K | Prefill 128K | Prefill 256K | Decode | Spec. decode | Command |
|-------|-----|-------------|--------------|--------------|--------|--------------|---------|
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 3090 x2 | | | | | | [plain](commands/serve_dsv41_tp2_3090.sh) · [DSPARK](commands/serve_dsv41_tp2_3090_dspark.sh) |
| [DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) | 3090 x2 | | | | | | [plain](commands/serve_0731_tp2_3090.sh) · [DSPARK](commands/serve_0731_dspark_tp2_3090.sh) |
| [Qwen3.8-Flash-Next](https://huggingface.co/lovedheart/Qwen3.8-Flash-Next-NVFP4-W4A16-ATTN-FP8-MTP-NVFP4) | 3090 x2 | | | | | | [NEXTN](commands/serve_qwen38_mtp_tp2_3090.sh) |
| [GLM-5.3-Flash-NVFP4](https://huggingface.co/nvidia/GLM-5.3-Flash-NVFP4) | 3090 x2 | | | | | | [plain](commands/serve_glm53_tp2_3090.sh) |
| [Qwen4-35B-A3B-FP8](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8) | 3090 x2 | | | | | | [FP8](commands/serve_qwen4_35b_a3b_fp8_tp2_3090.sh) |
| [Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 3090 x2 | | | | | | [NVFP4](commands/serve_qwen4_35b_a3b_nvfp4_tp2_3090.sh) |

### Reference hardware

Reference host for the tables above:

| Item | Spec |
|---|---|
| CPU | 2× AMD EPYC 7642 48-Core (96c/192t total, NPS4 ⇒ 8 NUMA nodes), `LK_THREADS=48` |
| Host RAM | 1 TiB DDR4-3200 (16-channel, 8 per socket) |
| RAM headroom | DeepSeek-V4.x peak ≈ 590 GB resident (≥ 640 GB advised); Qwen3.8 peak ≈ 335 GB |

---

## Why lk_moe

lk_moe spans a MoE model across **VRAM + system memory** and schedules experts across **CPU + GPU**
with NUMA awareness — reaching ~100% VRAM utilization and overlapping GPU prefill with hybrid decode.

| Role (per MoE layer) | Meaning | Env |
|---|---|---|
| **master switch** | `0` = stock vLLM pure-GPU, `1` = hybrid | `LK_MOE_HYBRID_ENABLED` |
| GPU-prefill layer | big batches on GPU, small on CPU | `LK_GPU_PREFILL_MIN_TOKENS` + `LK_GPU_PREFILL_SUB_M` |
| GPU-resident layer | weights stay in VRAM | `LK_GPU_RESIDENT_MOE_LAYERS` |

Requires x86 AVX2+ and an NVIDIA GPU (SM75+).

---

## Launch

Ready-made serve scripts (per model × topology) live in **[`commands/`](./commands/)**:

```
commands/
  serve_dsv41_*.sh        # DeepSeek-V4.1-Flash-1214
  serve_0731_*.sh         # DeepSeek-V4-Flash-0731
  serve_qwen38_*.sh       # Qwen3.8-Flash-Next
  serve_glm53_*.sh        # GLM-5.3-Flash
  serve_qwen4_*.sh        # Qwen4-35B-A3B (FP8 / NVFP4)
  serve_gemma4_*.sh       # Gemma-4-26B-A4B
```

Each script is a complete, self-contained `vllm serve …` (env + args). Pick by model and GPU
topology, adjust the model path, and run:

```bash
bash commands/serve_dsv41_tp2_3090_dspark.sh
```

---

## Configuration

### Engine and placement

| Env var | Default | Description |
|---|---|---|
| `LK_MOE_HYBRID_ENABLED` | `0` | master switch: `1` = hybrid, `0` = stock vLLM |
| `LK_THREADS` | cores / #GPUs | host decode thread count |
| `LK_THREAD_BINDING` | `NUMA_NODE` | `NUMA_NODE` or `CPU_CORE` |
| `LK_NUMA_INTERLEAVE` | `1` | interleave host weights across NUMA nodes |
| `LK_POWER_SAVING` | `0` | `1` = yield while idle (standby only) |
| `LK_GPU_RESIDENT_MOE_LAYERS` | none | layers kept in VRAM, e.g. `0`, `0-1,9` |
| `LK_GPU_RESIDENT_MOE_LAYERS_SPEC` / `_MTP` / `_DSPARK` | none | draft-layer placement (per-role override) |
| `LK_HF_MBOX` | `1` | early-start host-side decode mailbox; `0` = off |

### GPU prefill

| Env var | Default | Description |
|---|---|---|
| `LK_GPU_PREFILL_MIN_TOKENS` | `1024` | minimum prompt tokens for GPU prefill; `0` = CPU prefill only |
| `LK_GPU_PREFILL_ENGINE` | `cutlass` | `cutlass` (fastest long-context), `triton` (bit-matches CPU), or `flashinfer` (SM12x + NVFP4 only) |
| `LK_GPU_PREFILL_QUANT` | `w4a16` | `w4a16` (bf16 activations) or `w4a4` (4-bit activations, SM120 only) |
| `LK_GPU_PREFILL_SUB_M` | `0` | GPU prefill batch width in tokens; `0` = per-chunk |
| `LK_GPU_PREFILL_D_SLOTS` | `0` | GPU-prefill activation window in slot rows; `0` = one window per pass |
| `LK_GPU_PREFILL_WAVE_EXPERTS` | `-1` | experts per wave; `-1` = all experts in one wave |

### Expert cache

| Env var | Default | Description |
|---|---|---|
| `LK_POOL_SLOTS` | `0` | expert-cache slots per MoE layer in spare VRAM; `0` = off, must be ≥ `top_k` |
| `LK_POOL_DRAFT_SLOTS` | `0` | slots a draft layer may use; `0` = same as `LK_POOL_SLOTS` (keep ≥ `top_k`) |
| `LK_POOL_WINDOW` | `32` | expected-reuse window in decode steps (minimum 8) |
| `LK_POOL_INFLIGHT` | `16` | in-flight copy jobs / event-ring depth |
| `LK_POOL_DECODE` | on with cache | use cached experts on the GPU during decode; `0` = off |
| `LK_POOL_NO_STAGE` | `1` | fill path: `1` = direct per-fragment copy, `0` = coalesced slab copy |
| `LK_POOL_LOG` | `0` | print `[pool]` hit-rate stats every N decode steps |
| `LK_VERIFY_RESIDENT` | `1` | speculative verification reuses cached experts on the GPU; `0` = CPU only |
| `LK_POOL_ROW_CONTRACT` | `0` | make each decode row independent of which side computed it (slower) |
| `LK_POOL_LANE_JOIN` | `0` | join GPU/CPU halves in one rounding; needs `LK_POOL_ROW_CONTRACT` |
| `LK_POOL_PUBLISH_AGE` | `0` | derive the GPU/CPU split from routing history, not copy timing |

### Engram / NVMe

| Env var | Default | Description |
|---|---|---|
| `LK_ENGRAM_NVME` | `0` | DeepSeek-V4.1: serve Engram rows from the checkpoint file instead of host RAM |
| `LK_ENGRAM_NVME_CACHE_MB` | `1024` | hot-row cache in MB for NVMe Engram |
| `LK_ENGRAM_NVME_STAGING_MB` | `128` | staging buffer in MB for NVMe Engram |
| `LK_NVME_DIRECT` | `0` | read table rows directly from disk without the OS page cache |
| `LK_NVME_CACHE_MB` | `1024` | hot-row cache in MB for direct reads (alias of `LK_ENGRAM_NVME_CACHE_MB`) |

DeepSeek-V4.1 Engram tables on CPU use transparent huge pages by default; pass
`--engram-config '{"use_thp": false}'` to opt out.

### Diagnostics (all default off)

| Env var | Description |
|---|---|
| `LK_DIAG_DUMPS` | per-step state dumps |
| `LK_SUPER_CHUNK_CENSUS` | per-layer band/layout report |
| `LK_SUPER_CHUNK_TRACE` | report the first stage that produces a non-finite value |
| `LK_VRAM_LEDGER` | boot-time VRAM attribution report |
| `LK_ROUTE_PROBE` | per-step routing trace (requires expert cache) |
| `LK_POOL_DET_SPLIT` | deterministic GPU/CPU split timing for debugging |
| `LK_PP_DEBUG` | extra GPU-prefill tracing |
| `LK_GPU_PREFILL_CHECK` | validate GPU-prefill inputs (adds overhead) |

On a **mixed-arch host** add `FLASHINFER_CUDA_ARCH_LIST="<all ranks>"` (e.g. `"8.6 12.0f"`).

### Optimization tips

- Output performance: `--compilation-config '{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_DECODE_ONLY"}'`.
- GPU prefill: tune `LK_GPU_PREFILL_SUB_M` and `LK_GPU_PREFILL_D_SLOTS`; see the recipes under `commands/`.
- Heterogeneous TP (>2 PCIe GPUs): add `--disable-custom-all-reduce`.
- BIOS NUMA: AMD EPYC NPS4 / Intel Xeon SNC4, node count a multiple of GPU count.

---

## Install

```bash
pip install https://github.com/guqiong96/Lvllm/releases/download/lvllm-v2.6.0/lvllm-2.6.0-cp312-cp312-manylinux_2_34_x86_64.whl
# deps (incl. the bundled FlashInfer wheel with the SM120 sparse-MLA fix) resolve automatically
```

From source (needs GCC ≥ 13 for `<format>`):

```bash
git clone https://github.com/guqiong96/Lvllm.git && cd Lvllm
for d in /opt/rh/gcc-toolset-{14,13}/enable; do [ -f "$d" ] && source "$d" && break; done   # RHEL/Rocky
VLLM_VERSION_OVERRIDE="2.6.0" CMAKE_BUILD_TYPE=Release pip install -e . --no-build-isolation
```

---

## Patches

- **In this repo**: only the lk_moe integration — [`patches/01_lk_moe__71888f507a.patch`](./patches/01_lk_moe__71888f507a.patch),
  a single diff of the current tree over upstream base `71888f507a`.
  ```bash
  git checkout 71888f507a && git apply patches/01_lk_moe__71888f507a.patch
  ```
- The per-model / PR patches are **not** shipped here; they live in `~/Downloads/opencode/patches/`.

---

## Release / history

See **<https://github.com/guqiong96/Lvllm/releases>**.
