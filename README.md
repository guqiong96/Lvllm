# LvLLM

**LvLLM = [vLLM](https://github.com/vllm-project/vllm) + [lk_moe](https://pypi.org/project/lk-moe/)**,
plus **SM80/86/89 adaptation** and **SM120 tuning/fixes** for popular new models
(DeepSeek-V4/V4.1, Qwen3.8, GLM-5.3, …).

- **lk_moe** is the CPU+GPU hybrid, NUMA-aware MoE engine (pip-installable); vLLM provides the GPU
  path. LvLLM is lk_moe's integration into vLLM **plus** the low-arch (SM80/86/89) bring-up and
  SM120 fixes for these models.
- **Fully optional**: with `LVLLM_MOE_NUMA_ENABLED=0` it behaves exactly like stock vLLM.

---

## Model support

| Model | SM80 | SM86 | SM89 | SM90 | SM100 | SM120 | spec-decode |
|-------|------|------|------|------|-------|-------|-------------|
| DeepSeek-V4.1-Flash | ✅ new | ✅ new | ✅ new | ✅ native | ✅ native | ✅ fixed | ✅ dspark |
| DeepSeek-V4-Flash (0731) | ✅ new | ✅ new | ✅ new | ✅ native | ✅ native | ✅ native | ✅ dspark |
| Qwen3.8-Flash-Next | ✅ new | ✅ new | ✅ new | ✅ native | ✅ native | ✅ new | ✅ MTP |
| GLM-5.3-Flash | ✅ new | ✅ new | ✅ new | ✅ native | ✅ native | ✅ fixed | ✅ MTP |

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

Single request, greedy decode (t/s). Each cell = **plain / spec** t/s; spec = **dspark** for
DeepSeek-V4.x, **MTP** for Qwen3.8. `—` = not applicable. Full hardware tables: [`RELEASE_NOTES.md`](./RELEASE_NOTES.md).

| Model | SM120 TP2 (2× 5060 Ti) | SM86 TP2 (2× 3090) | Mixed TP4 (3090×2 + 5060 Ti×2) |
|-------|-------------------------|--------------------|--------------------------------|
| DeepSeek-V4.1-Flash | 25 / 32–37 | 27 / 26–40 | 22 / 24–34 |
| DeepSeek-V4-Flash (0731) | 28 / up to 44.8 | 30.6–31.1 / 36–43 | 30.5–33.6 / 38–43.5 |
| Qwen3.6-35B-A3B | — | 137.9 / 248.8 | — |
| Qwen3.8-Flash-Next | — | 45 / — | 40.3–40.6 / up to 78 |
| GLM-5.3-Flash | 20.8 / — | 22–23 / — | 22.4 / — |

### 2× RTX 5060 Ti (SM120, TP2)

Same layout as the lsglang table: prefill at 32K / 128K / 256K prompt length, then
greedy decode with a 2048-token output. `—` = not measured. Rows marked † deviate
from the lsglang recipe and say why.

| Model | GPU | Prefill 32K | Prefill 128K | Prefill 256K | Decode | Spec. decode | Command |
|-------|-----|-------------|--------------|--------------|--------|--------------|---------|
| [Qwen3.6-35B-A3B](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) | 5060 Ti x2 | **5952 t/s** | — | — | **182 t/s** † | — | [NEXTN](commands/serve_qwen36_mtp_tp2_5060ti.sh) |
| [Qwen3.8-Flash-Next](https://huggingface.co/lovedheart/Qwen3.8-Flash-Next-NVFP4-W4A16-ATTN-FP8-MTP-NVFP4) | 5060 Ti x2 | **2070 t/s** | **2120 t/s** | **2047 t/s** | **42.5 t/s** ‡ | — | [plain](commands/serve_qwen38_tp2_5060ti.sh) |

‡ measured with `LK_GPU_PREFILL_SUB_M=16384`: at the recipe's 32768 the profile
peak (2.83 GiB against 1.48 GiB at 16384) leaves the 262144-token context 0.93 GiB
short. Prefill 32K/128K/256K and decode with a 2048-token output, 2026-11-11;
quality gate on the reference corpus: median ppl 5.697 against lsglang's 5.573.

† decode measured with a 164-token prompt and a full 2048-token output
(`ignore_eos`), 2026-11-11. The reference row for this model publishes the 32K
prefill only (5332 t/s); ours is +11.6% on the same shape. Quality gate on the
reference corpus: median ppl 8.164 against lsglang's 8.108.

### 2× RTX 3090 (SM86, TP2)

Same layout as the tables above: prefill at 32K / 128K / 256K prompt length, then
greedy decode with a 2048-token output. `—` = not measured yet. Every number is
from the mirror in `commands/` against its lsglang reference recipe.

| Model | GPU | Prefill 32K | Prefill 128K | Prefill 256K | Decode | Spec. decode | Command |
|-------|-----|-------------|--------------|--------------|--------|--------------|---------|
| [Qwen3.6-35B-A3B](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) | 3090 x2 | **5433 t/s** | **4367 t/s** | **2986 t/s** | **137.9 t/s** | — | [plain](commands/serve_qwen36_tp2_3090.sh) |
| [Qwen3.6-35B-A3B](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) | 3090 x2 | **5206 t/s** | **4140 t/s** | **2788 t/s** | — | **248.8 t/s** | [NEXTN](commands/serve_qwen36_mtp_tp2_3090.sh) |
| [Qwen3.8-Flash-Next](https://huggingface.co/lovedheart/Qwen3.8-Flash-Next-NVFP4-W4A16-ATTN-FP8-MTP-NVFP4) | 3090 x2 | **1764 t/s** | — § | — § | — | **95.0 t/s** | [NEXTN](commands/serve_qwen38_mtp_tp2_3090.sh) |

Quality gate on the reference corpus, same day: Qwen3.6 plain median ppl **8.134**
against lsglang's 8.108, its NEXTN **8.171**; Qwen3.8 NEXTN **5.637** against
lsglang's 5.573. Decode is a 2048-token greedy run
(`ignore_eos`) on a short prompt, delta against a 128-token run. KV pools:
1,317,087 tokens (plain) and 1,152,000 (NEXTN) at `--gpu-memory-utilization 0.90`;
402,426 for Qwen3.8 NEXTN at the reference's 0.95.

§ 128K and 256K prompts OOM on this model while a 32K one passes: the MTP draft's
prefill peak scales with the step width, and behind the 262144-token KV pool only
about 600 MiB of transient room is left (`Tried to allocate 1.22 GiB`). The
recipe is at the reference's memory fraction, so the gap is vLLM's prefill
accounting, not a recipe drift; it is tracked in the ops journal.

The other 3090 mirrors are not in the table yet because each is blocked by a
defect with its own root cause, not by a recipe drift:

- `serve_0731_tp2_3090.sh` / `..._dspark...`: the q head padding fix and the
  context budget landed, but the run that followed was pathological (298 s for a
  4-token completion), so its numbers are not publishable.
- `serve_dsv41_tp2_3090.sh` and its four variants: the boot OOM is fixed, and the
  gate passes at median ppl 5.025 (lsglang 5.217) with the GPU-prefill tier
  disabled -- but with the tier on, the first long prompt faults, and tier-off
  costs 8x prefill (112 t/s at 32K vs ~900). The fault is localised to the MLA
  prefill's SWA KV gather on an 8000-token chunk: per-stage synchronisations
  report `mla.prefill.enter:8000` clean and `mla.kv_gather.done:8000` failed,
  while every warmup width up to 1023 is clean. lk_moe's cutlass prefill only
  sees it downstream -- its own entry sync already fails on that call.
- `serve_glm53_tp2_3090.sh`: the profile run OOMs while sizing the KV cache, so
  the reported "available KV" (0.98 GiB against 3.06 GiB needed) is an artifact;
  the reference fits the same 262,144-token context at the same memory fraction.
- `serve_qwen38_tp2_3090.sh` / `..._mtp...`: the long-prompt defect is closed -- a
  prompt whose prefill step is wider than the inner chunk used to return HTTP 400
  with NaN `prompt_logprobs`, and now returns 200. A sliced step used to run the
  PLE short convolution per slice; every attention group now exposes its
  whole-step metadata and that convolution runs once on it, while GDN and QSA
  stay sliced as the reference does. The gate reads median ppl 5.506 against
  lsglang's 5.573. The plain mirror's speed numbers are still to be taken.
- `serve_glm53_tp4_3090.sh` needs four GPUs; only the 3090 pair is free here.

### Reference hardware

All numbers above were measured on one host:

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
| **master switch** | `0` = stock vLLM pure-GPU, `1` = hybrid | `LVLLM_MOE_NUMA_ENABLED` |
| GPU-prefill layer | big batches on GPU, small on CPU | `LVLLM_GPU_PREFILL_MIN_BATCH_SIZE` + `LVLLM_GPU_PREFETCH_WINDOW` |
| GPU-resident layer | weights stay in VRAM | `LVLLM_GPU_RESIDENT_MOE_LAYERS` |

Requires x86 AVX2+ and an NVIDIA GPU (SM75+).

---

## Launch

Ready-made serve scripts (per model × topology) live in **[`commands/`](./commands/)**:

```
commands/
  dsv4_0731_serve_tp2_{3090,5060ti}[_dspark].sh   dsv4_0731_serve_tp4[_dspark].sh   # DeepSeek-V4-Flash 0731
  dsv41_serve_tp2_3090_dspark.sh                                                     # DeepSeek-V4.1-Flash
  qwen38_serve_tp2_{3090,5060ti}[_mtp].sh          qwen38_serve_tp4[_mtp].sh         # Qwen3.8-Flash-Next
  glm53_serve_tp2_{3090,5060ti}[_plain].sh         glm53_serve_tp4.sh                # GLM-5.3-Flash (--kv-cache-dtype bfloat16 on sm8x)
```

Each script is a complete, self-contained `vllm serve …` (env + args). Pick by model and GPU
topology, adjust the model path, and run:

```bash
bash commands/dsv4_0731_serve_tp4_dspark.sh
```

---

## Configuration

| Env var | Default | Description |
|---|---|---|
| `LVLLM_MOE_NUMA_ENABLED` | `0` | hybrid on/off (`0` = stock vLLM) |
| `LK_THREADS` | — | threads = physical cores ÷ #GPUs |
| `LK_THREAD_BINDING` | `CPU_CORE` | `CPU_CORE` (best) / `NUMA_NODE` |
| `LVLLM_GPU_PREFETCH_WINDOW` | — | prefetch window, typically `1` |
| `LVLLM_GPU_PREFILL_MIN_BATCH_SIZE` | — | GPU prefill starts at input ≥ value; `0` = off |
| `LVLLM_GPU_RESIDENT_MOE_LAYERS` | none | expert layers in VRAM, e.g. `0`, `0-1,9` |
| `LVLLM_ENABLE_NUMA_INTERLEAVE` | `1` | avoid NUMA node OOM |
| `LK_POWER_SAVING` | `0` | `1` = CPU power saving |
| `VLLM_DSV4_UNPACK_INDEXER` | `0` | DeepSeek-V4.x: carve indexer pages out of the interleaved KV pool (mixed-arch TP prefix-reuse crash workaround) |

On a **mixed-arch host** add `FLASHINFER_CUDA_ARCH_LIST="<all ranks>"` (e.g. `"8.6 12.0f"`).

### Optimization tips

- Output performance: `--compilation-config '{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_DECODE_ONLY"}'`.
- Enable GPU prefill: `LVLLM_GPU_PREFETCH_WINDOW=1`, `LVLLM_GPU_PREFILL_MIN_BATCH_SIZE=4096`,
  `--max-num-batched-tokens 32000`; disable with `…MIN_BATCH_SIZE=0` + `--max-num-batched-tokens 4096`.
- Heterogeneous TP (>2 PCIe GPUs): add `--disable-custom-all-reduce`.
- BIOS NUMA: AMD EPYC NPS4 / Intel SNC4, node count a multiple of GPU count.

---

## Install

```bash
pip install https://github.com/guqiong96/Lvllm/releases/download/lvllm-v2.5.2/lvllm-2.5.2-cp312-cp312-manylinux_2_34_x86_64.whl
# deps (incl. the bundled FlashInfer wheel with the SM120 sparse-MLA fix) resolve automatically
```

From source (needs GCC ≥ 13 for `<format>`):

```bash
git clone https://github.com/guqiong96/Lvllm.git && cd Lvllm
for d in /opt/rh/gcc-toolset-{14,13}/enable; do [ -f "$d" ] && source "$d" && break; done   # RHEL/Rocky
VLLM_VERSION_OVERRIDE="2.5.1" CMAKE_BUILD_TYPE=Release pip install -e . --no-build-isolation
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
