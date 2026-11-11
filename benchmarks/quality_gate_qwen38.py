#!/usr/bin/env python3
"""Quality gate for a running vLLM instance (nll / ppl / sanity).

Port of the shared three-check gate (START.md §8, memory/shared/gates.md) to
vLLM's OpenAI API. Teacher-forced scoring uses ``prompt_logprobs`` (vLLM
extension) so a lucky sample cannot pass for the wrong reason.

  nll     perfectly predictable repeated text; correct scoring gives NLL ~0,
          a clipped/collapsed prefill window pushes it to ln(vocab) ~ 12.4
  ppl     real English documents, teacher-forced, median PPL across slices
  sanity  one greedy factual answer ("capital of France" -> paris)

Usage:
  LVLLM_URL=http://127.0.0.1:8072 LVLLM_MODEL=Qwen3.8-Flash-Next-NVFP4 \\
  python3 benchmarks/quality_gate_qwen38.py [--ppl-slices 4]

Exit code 0 only when all three checks pass.
"""
import argparse
import json
import math
import os
import statistics
import sys
import urllib.request

URL = os.environ.get("LVLLM_URL", "http://127.0.0.1:8072").rstrip("/")
MODEL = os.environ.get("LVLLM_MODEL", "Qwen3.8-Flash-Next-NVFP4")

NLL_TEXT = "The quick brown fox jumps over the lazy dog. "
NLL_REPEATS = (40, 44, 90, 175)
NLL_LIMIT = 0.30
PPL_LIMIT = 12.0

PPL_DOCS = [
    "The committee reviewed the quarterly filing, then compared it with the "
    "audited statements and the risk register. Several discrepancies in the "
    "treatment of deferred revenue were noted, and the amortization schedule "
    "for intangible assets was revised. Management agreed to restate the "
    "prior-year figures before the next board meeting, subject to the "
    "auditors' final opinion and a follow-up review of internal controls.",
    "Marine biologists have observed that kelp forests respond quickly to "
    "changes in ocean temperature. When a marine heatwave persists for more "
    "than a few weeks, the canopy thins and urchin populations expand, which "
    "in turn reduces the habitat available for juvenile fish. Restoration "
    "projects therefore focus on removing urchins and transplanting healthy "
    "holdfasts during the cooler months of the year.",
    "The railway was built in stages between 1881 and 1889, largely by hand. "
    "Workers cut tunnels through granite using explosives and steam drills, "
    "while supply trains advanced only a few kilometers each month. When the "
    "final spike was driven, the journey between the two cities fell from "
    "three weeks by wagon to less than two days, transforming the regional "
    "grain trade almost overnight.",
    "In distributed systems, a leader election protocol must tolerate both "
    "crash failures and network partitions. Raft divides time into terms, "
    "elects a single leader per term, and replicates a log of commands to a "
    "quorum of followers. Because log entries carry the term in which they "
    "were created, a new leader can safely overwrite uncommitted entries "
    "from previous terms without violating the safety property.",
]


def post(path: str, body: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        URL + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def score_prompt(text: str, max_tokens: int = 1) -> float:
    """Mean NLL of the prompt's own tokens (teacher-forced)."""
    d = post(
        "/v1/completions",
        {
            "model": MODEL,
            "prompt": text,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "echo": True,
            "prompt_logprobs": 0,
        },
    )
    plp = d["choices"][0].get("prompt_logprobs")
    if not plp:
        raise RuntimeError(f"no prompt_logprobs in response: {list(d['choices'][0])}")
    vals = []
    for idx, entry in enumerate(plp):
        if idx == 0 or entry is None:
            continue
        # entry is {token_id: {logprob, rank, ...}}
        lp = next(iter(entry.values()))["logprob"]
        if lp is None:
            continue
        vals.append(-float(lp))
    if not vals:
        raise RuntimeError("prompt_logprobs carried no scorable positions")
    return sum(vals) / len(vals)


def warmup() -> None:
    """Absorb one-time JIT before scoring.

    Three paths compile on first real traffic and vLLM's built-in warmup does
    not cover them for this model:
      * `_topk_log_softmax_kernel`  - prompt_logprobs scoring (only this gate
        uses it; the chat path never does)
      * `store_cache_checkpoints_kernel` - PLE/mamba prefill checkpoint export
      * `HcDownSiluMma` - fused HC down+SiLU, compiled per M bucket
    One ~600-token teacher-forced completion plus one non-greedy chat exercise
    all three before the first measured slice.
    """
    try:
        # Cover both prefill-length variants of the mamba checkpoint kernel:
        # the first measured slice is short (N=40 repeats), the doc PPL slices
        # are long. A single long warmup leaves the short variant to compile
        # inside the first measured check.
        score_prompt("The quick brown fox jumps over the lazy dog. " * NLL_REPEATS[0])
        score_prompt("The quick brown fox jumps over the lazy dog. " * 120)
        post("/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say OK."}],
            "temperature": 1.0,
            "max_tokens": 8,
        })
    except Exception as e:
        print(f"WARNING: warmup failed: {e!r}", flush=True)


def sanity() -> str:
    d = post(
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": "What is the capital of France? Answer with one word.",
                }
            ],
            "temperature": 0.0,
            # The chat template spends the first tokens on formatting/newlines
            # ("\n\nParis" is 3 tokens after that); 16 truncated to empty with
            # finish_reason=length, which is a budget bug in the check, not an
            # answer. Thinking models spend the budget on reasoning first:
            # measured on Qwen3.6-35B-A3B 2026-11-11, 64 tokens produced
            # finish_reason=length with content=None and 91 reasoning tokens
            # before "Paris", so the budget has to hold the reasoning too.
            "max_tokens": 256,
        },
    )
    return (d["choices"][0]["message"]["content"] or "").strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppl-slices", type=int, default=len(PPL_DOCS))
    args = ap.parse_args()
    warmup()
    ok = True

    print("== nll (perfectly predictable text; limit %.2f)" % NLL_LIMIT)
    for n in NLL_REPEATS:
        nll = score_prompt(NLL_TEXT * n)
        good = nll <= NLL_LIMIT
        ok &= good
        print(f"  N={n:4d}  nll={nll:7.4f}  {'PASS' if good else 'FAIL'}")

    print("== ppl (teacher-forced, median limit %.1f)" % PPL_LIMIT)
    ppls = []
    for i, doc in enumerate(PPL_DOCS[: args.ppl_slices]):
        nll = score_prompt(doc)
        ppl = math.exp(min(nll, 20.0))
        ppls.append(ppl)
        print(f"  doc{i}  ppl={ppl:8.3f}  {'PASS' if ppl <= PPL_LIMIT else 'FAIL'}")
    med = statistics.median(ppls) if ppls else float("inf")
    good = med <= PPL_LIMIT
    ok &= good
    print(f"  median ppl={med:.3f}  {'PASS' if good else 'FAIL'}")

    print("== sanity")
    ans = sanity()
    good = "paris" in ans.lower()
    ok &= good
    print(f"  answer={ans!r}  {'PASS' if good else 'FAIL'}")

    print("\nGATE PASSED" if ok else "\nGATE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
