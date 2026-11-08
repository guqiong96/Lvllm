#!/usr/bin/env python3
"""Server-side 32K prefill profiler for a running vLLM instance.

Mirrors the shared speed gate (memory/shared/gates.md §2): POST /start_profile,
send one 32K prompt, POST /stop_profile, then aggregate the torch-profiler
trace by kernel name. Prints GPU busy / wall and the top kernels so a kernel
whose share moved can be explained.

Usage:
  LVLLM_URL=http://127.0.0.1:8072 python3 benchmarks/profile_32k.py \
      [--tokens 32768] [--runs 3] [--trace-dir /tmp/opencode/profiles]

Run three times and discard the first (LK_POWER_SAVING wake penalty + first
compile), per the same discipline as the shared gate.
"""
import argparse
import glob
import gzip
import json
import os
import statistics
import sys
import time
import urllib.request

URL = os.environ.get("LVLLM_URL", "http://127.0.0.1:8072").rstrip("/")
FILLER = (
    "The committee reviewed the quarterly filing, then compared it with the "
    "audited statements, the risk register, and the prior-year notes, noting "
    "several discrepancies in the treatment of deferred revenue and the "
    "amortization schedule for intangible assets. "
)


def post(path: str, body: dict | None = None, timeout: int = 300):
    data = b"" if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        URL + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
        return json.loads(raw) if raw else None


def completion(prompt: str, max_tokens: int = 1) -> dict:
    return post(
        "/v1/completions",
        {
            "model": os.environ.get("LVLLM_MODEL", "Qwen3.8-Flash-Next-NVFP4"),
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        },
        timeout=1800,
    )


def newest_trace(trace_dir: str) -> str | None:
    pats = ("**/*.pt.trace.json.gz", "**/*.pt.trace.json", "**/*.json.gz")
    files: list[str] = []
    for p in pats:
        files += glob.glob(os.path.join(trace_dir, p), recursive=True)
    return max(files, key=os.path.getmtime) if files else None


def load_trace(path: str) -> dict:
    if path.endswith(".gz"):
        with gzip.open(path, "rt", errors="ignore") as f:
            return json.load(f)
    with open(path, errors="ignore") as f:
        return json.load(f)


def summarize(trace: dict, wall: float) -> dict:
    ev = trace.get("traceEvents") or trace.get("events") or []
    kernels = [e for e in ev if e.get("cat") == "kernel" and e.get("dur")]
    total = sum(e["dur"] for e in kernels)
    begins = [e["ts"] for e in kernels]
    ends = [e["ts"] + e["dur"] for e in kernels]
    span = (max(ends) - min(begins)) / 1e6 if kernels else 0.0
    by = {}
    for e in kernels:
        by[e.get("name", "?")] = by.get(e.get("name", "?"), 0) + e["dur"]
    top = sorted(by.items(), key=lambda kv: -kv[1])[:10]
    return {
        "wall_client_s": wall,
        "gpu_span_s": span,
        "gpu_busy_s": total / 1e6,
        "busy_over_wall": (total / 1e6) / wall if wall else 0.0,
        "top": [(n, d / 1e6) for n, d in top],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--runs", type=int, default=1,
                    help="profiled sessions; keep at 1 -- each dump blocks the engine")
    ap.add_argument("--trace-dir", default=os.environ.get("PROFILER_DIR", "/tmp/opencode/profiles"))
    args = ap.parse_args()

    reps = max(1, args.tokens // 36)
    prompt = FILLER * reps
    results = []
    for i in range(args.runs):
        try:
            post("/reset_prefix_cache")
        except Exception:
            pass
        # Bounded session: max_iterations lets the profiler stop itself even
        # if /stop_profile is lost (an unbounded session wedges the EngineCore
        # in a multi-minute trace dump -> shm_broadcast timeouts).
        post("/start_profile", {"max_iterations": 3, "profile_prefix": f"p32k_{i}"})
        t0 = time.time()
        d = completion(prompt, 1)
        wall = time.time() - t0
        try:
            post("/stop_profile", timeout=60)
        except Exception:
            pass
        toks = d["usage"]["prompt_tokens"]
        # Poll for the dump instead of racing it.
        deadline = time.time() + 180
        tr = None
        stable = None
        while time.time() < deadline:
            cand = newest_trace(args.trace_dir)
            if cand and os.path.getmtime(cand) >= t0:
                size = os.path.getsize(cand)
                if stable == (cand, size):
                    tr = cand
                    break
                stable = (cand, size)
            time.sleep(3.0)
        if tr is None:
            tr = newest_trace(args.trace_dir)
        if not tr:
            print(f"run{i}: no trace under {args.trace_dir}")
            return 2
        trace = None
        for _ in range(5):
            try:
                trace = load_trace(tr)
                break
            except Exception:
                time.sleep(2.0)
        if trace is None:
            print(f"run{i}: trace unreadable after retries: {tr}")
            return 2
        s = summarize(trace, wall)
        s["tokens"] = toks
        results.append(s)
        print(
            f"run{i}: tokens={toks} wall={wall:.2f}s "
            f"gpu_busy={s['gpu_busy_s']:.2f}s span={s['gpu_span_s']:.2f}s "
            f"busy/wall={s['busy_over_wall']:.2f} ({toks / wall:.0f} tok/s)"
        )
        for name, dur in s["top"]:
            print(f"    {100 * dur / max(s['gpu_busy_s'], 1e-9):6.2f}%  {dur:7.3f}s  {name[:90]}")

    kept = results[1:] if len(results) > 1 else results
    print(
        f"\nmedian(kept last {len(kept)}): wall={statistics.median(r['wall_client_s'] for r in kept):.2f}s  "
        f"tok/s={statistics.median(r['tokens'] / r['wall_client_s'] for r in kept):.0f}  "
        f"busy/wall={statistics.median(r['busy_over_wall'] for r in kept):.2f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
