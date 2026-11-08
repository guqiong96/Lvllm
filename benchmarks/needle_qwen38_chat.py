#!/usr/bin/env python3
"""Qwen3.8 long-context needle suite (24 cases) over the OpenAI chat API.

Model/scenario-specific test script for official requests
(memory/coord/templates/test-request.md): it only drives a READY service and
never starts/stops it. The generic harness (quality_gate / profile_prefill /
wait_ready / VRAM sampling) stays with the test-scheduling session.

Cases are the T0/T45/T150 x (depth 10/50/90 retrieval, numeric retrieval,
two-needle aggregation, format, HTML, long prose) matrix used against
lsglang, so results are comparable case by case.

Usage:
  LVLLM_URL=http://127.0.0.1:8072 \
  LVLLM_MODEL=Qwen3.8-Flash-Next-NVFP4 \
  python3 benchmarks/needle_qwen38_chat.py [case-substring]

Exit code 0 only when every selected case passes.
"""
import json
import os
import sys
import urllib.request

URL = os.environ.get("LVLLM_URL", "http://127.0.0.1:8072").rstrip("/")
MODEL = os.environ.get("LVLLM_MODEL", "Qwen3.8-Flash-Next-NVFP4")

FILLER = (
    "The committee reviewed the quarterly filing, then compared it with the "
    "audited statements, the risk register, and the prior-year notes, noting "
    "several discrepancies in the treatment of deferred revenue and the "
    "amortization schedule for intangible assets. "
)
NEEDLE = "Project code KX-7741 is owned by Lin Qing, and its budget is 3860 units. "


_FLUSH_WARNED = False


def flush() -> bool:
    """Reset the prefix cache between cases.

    /reset_prefix_cache only exists when the server runs with
    VLLM_SERVER_DEV_MODE=1; without it every case would silently share the
    prefix cache. Warn once instead of hiding it, and keep the run going so
    the matrix is still produced.
    """
    global _FLUSH_WARNED
    for path in ("/reset_prefix_cache", "/flush_cache"):
        try:
            urllib.request.urlopen(
                urllib.request.Request(URL + path, data=b""), timeout=120
            ).read()
            return True
        except Exception:
            continue
    if not _FLUSH_WARNED:
        _FLUSH_WARNED = True
        print(
            "WARNING: no prefix-cache reset endpoint (start the server with "
            "VLLM_SERVER_DEV_MODE=1); cases may share cached prefixes",
            flush=True,
        )
    return False


def warmup() -> None:
    """Absorb one-time JIT of the serving paths before the case matrix.

    vLLM's kernel warmup builds only a decode_query_len+1 prefill, so three
    paths still compile on the first *real* request:
      * `_gumbel_sample_kernel`      (non-fused sampler path)
      * `store_cache_checkpoints_kernel` (PLE/mamba prefill checkpoint export,
        needs a prefill longer than the conv checkpoint window)
      * `HcDownSiluMma`              (fused HC down+SiLU, compiled per M bucket)
    Send one ~600-token non-greedy prefill, then a short decode, so all of
    them land here instead of inside a measured case.
    """
    try:
        chat(FILLER * 12, "Say OK.", 8, temperature=1.0)
        chat("Warmup.", "Say OK.", 8, temperature=1.0)
    except Exception:
        pass


def chat(
    context: str, question: str, max_tokens: int, temperature: float = 0.0
) -> dict:
    body = json.dumps(
        {
            "model": MODEL,
            "messages": [
                {"role": "user", "content": context + "\n\n" + question}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            # Retrieval, not reasoning: thinking mode spends the token budget
            # on reasoning_content and leaves content empty (out=len==max_tokens),
            # which reads as a miss.
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    req = urllib.request.Request(
        URL + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def bury(n: int, depth: float, task: str) -> str:
    """Needle inside n repeats of the filler at the given depth."""
    k = max(0, min(n, int(n * depth)))
    return FILLER * k + NEEDLE + FILLER * max(0, n - k) + "\n\n" + task


def build_cases():
    cases = []
    for n, tag in ((0, "short"), (45, "mid"), (150, "long")):
        for d in (0.1, 0.5, 0.9):
            cases.append(
                (
                    f"retr_{tag}_d{int(d * 100)}",
                    bury(n, d, "Who owns project KX-7741? Answer with the name only."),
                    lambda t: "Lin Qing" in t or "林清" in t,
                    200,
                )
            )
        cases.append(
            (
                f"num_{tag}",
                bury(
                    n,
                    0.5,
                    "What is the budget of KX-7741 in units? "
                    "Answer with the number only.",
                ),
                lambda t: "3860" in t,
                200,
            )
        )
        cases.append(
            (
                f"agg_{tag}",
                bury(n, 0.0, "").replace(NEEDLE, "")
                + FILLER * (n // 2)
                + "Constant ALPHA equals 12. "
                + FILLER * (n - n // 2)
                + "\n\nConstant BETA equals 8. What is ALPHA times BETA? "
                "Answer with the number only.",
                lambda t: "96" in t,
                200,
            )
        )
        cases.append(
            (
                f"fmt_{tag}",
                bury(n, 0.5, "Reply with exactly one word: banana"),
                lambda t: "banana" in t.lower(),
                200,
            )
        )
        cases.append(
            (
                f"html_{tag}",
                bury(
                    n,
                    0.5,
                    "Output one complete minimal HTML page with an <h1> "
                    "reading WAVE and a table that has exactly 3 rows. "
                    "No prose.",
                ),
                lambda t: "<h1" in t.lower() and t.lower().count("<tr") >= 3,
                512,
            )
        )
        cases.append(
            (
                f"prose_{tag}",
                bury(
                    n,
                    0.5,
                    "Write 200 words about the harbour at dawn. "
                    "Do not stop early.",
                ),
                lambda t: len(t.split()) >= 120,
                400,
            )
        )
    return cases


def main() -> int:
    only = sys.argv[1] if len(sys.argv) > 1 else None
    warmup()
    npass = nfail = 0
    for name, prompt, check, mt in build_cases():
        if only and only not in name:
            continue
        flush()
        context, _, question = prompt.rpartition("\n\n")
        if not question:
            context, question = prompt, ""
        try:
            d = chat(context, question, mt)
        except Exception as e:
            print(f"{name:18s} ERROR {e!r}", flush=True)
            nfail += 1
            continue
        ch = (d.get("choices") or [{}])[0]
        t = (ch.get("message") or {}).get("content") or ""
        u = d.get("usage") or {}
        ok = check(t)
        npass += ok
        nfail += not ok
        print(
            f"{name:18s} in={u.get('prompt_tokens', 0):>6} "
            f"out={u.get('completion_tokens', 0):>4} "
            f"{'PASS' if ok else 'FAIL'}  {t[:60]!r}",
            flush=True,
        )
    print(f"\n{npass} pass / {nfail} fail")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
