#!/usr/bin/env python3
"""Long-prefix needle probe for lvllm instances (gates.md 1.1), OpenAI API shape.

The shared probe drives sglang's /generate, which lvllm does not serve. The
prompt, the needle and the repetition test are imported from it, so a pass here
means the same thing. One extra thing is measured: the cache evidence, which
this build only reports through /metrics counters.

Chat shape on purpose: the needle is asked in a user turn, so a turn that
continues the document instead of answering it fails the check. A bare
/v1/completions call cannot make that judgement -- a healthy build splits the
same greedy prompt across several output classes above ~5K tokens (QSA top-k
ties across the k-th boundary).
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

SHARED = Path.home() / "Downloads/opencode/tools/lsglang/prefix_cache_longprobe.py"

MODEL = "probe"
# A reasoning model spends these tokens on reasoning before the answer, so a
# budget sized for the answer alone truncates a healthy reply.
NEW_TOKENS = 512


def load_shared():
    """The shared probe ships no package; read it from its path."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("prefix_cache_longprobe", SHARED)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def post(url, path, payload=None, timeout=900):
    # A body-less call must still be a POST: urllib picks GET when data is None,
    # and the reset route answers 405 to that.
    data = json.dumps(payload if payload is not None else {}).encode()
    request = urllib.request.Request(
        f"{url}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    return json.load(urllib.request.urlopen(request, timeout=timeout))


def get(url, path, timeout=60):
    with urllib.request.urlopen(f"{url}{path}", timeout=timeout) as response:
        return json.load(response)


def counters(url):
    """Token counters of the prefix cache, read straight off /metrics."""
    with urllib.request.urlopen(f"{url}/metrics", timeout=60) as response:
        body = response.read().decode()
    found = {}
    for line in body.splitlines():
        for name in ("prefix_cache_queries_total", "prefix_cache_hits_total"):
            if line.startswith(f"vllm:{name}{{"):
                found[name] = float(line.rsplit(" ", 1)[1])
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8072")
    ap.add_argument("--model", default=None, help="defaults to /v1/models[0]")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--new-tokens", type=int, default=NEW_TOKENS)
    args = ap.parse_args()

    shared = load_shared()
    model = args.model or get(args.url, "/v1/models")["data"][0]["id"]
    try:
        post(args.url, "/reset_prefix_cache")
    except Exception as exc:  # a missing dev route is reported, not fatal
        print(f"reset: unavailable ({exc})", flush=True)

    before = counters(args.url)
    answers = []
    for index in range(1, args.n + 1):
        tag = f"L{index}"
        document = shared.build(tag)
        mid = len(document) // 2
        # The shared prompt is document + needle + question. The system turn
        # keeps the whole thing a shared prefix; the user turn is the question.
        head, question = document.rsplit("Question:", 1)
        reply = post(
            args.url,
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": head},
                    {"role": "user", "content": "Question:" + question},
                ],
                "temperature": 0.0,
                "max_tokens": args.new_tokens,
            },
        )
        choice = reply["choices"][0]
        got = (choice["message"]["content"] or "").strip()
        owner = shared.NEEDLE.split(" is owned by ")[1].strip(". ")
        record = {
            "tag": tag,
            "prompt_chars": len(document),
            "ok": owner in got or "林清" in got,
            "truncated": choice.get("finish_reason") == "length",
            "repeat": shared._repeat_run(got),
            "head": got[:120].replace("\n", " "),
        }
        answers.append(record)
        print(
            f"  {tag}: prompt_chars={record['prompt_chars']} "
            f"answer_ok={record['ok']} repeat_run={record['repeat']} "
            f"finish={choice.get('finish_reason')}",
            flush=True,
        )
        print(f"    head={record['head']!r}", flush=True)

    after = counters(args.url)
    queried = after.get("prefix_cache_queries_total", 0) - before.get(
        "prefix_cache_queries_total", 0
    )
    hit = after.get("prefix_cache_hits_total", 0) - before.get(
        "prefix_cache_hits_total", 0
    )
    print(
        f"cache over the window: queried={queried:.0f} hit={hit:.0f} "
        + (f"ratio={hit / queried:.3f}" if queried else "ratio=n/a"),
        flush=True,
    )
    missed = [a["tag"] for a in answers if not a["ok"]]
    repeating = [a["tag"] for a in answers if a["repeat"] > 2]
    # A truncated turn has spent the budget without reaching an answer. It still
    # fails: a check that ignores it would pass on an under-budgeted model.
    truncated = [a["tag"] for a in answers if a["truncated"]]
    verdict = "PASS" if not missed and not repeating and not truncated else "FAIL"
    answered = [a["tag"] for a in answers if a["ok"]]
    print(
        f"\n{verdict}: needle {len(answered)}/{args.n}"
        + (f" missed={missed}" if missed else "")
        + (f" truncated={truncated}" if truncated else "")
        + (f" repeating={repeating}" if repeating else ""),
        flush=True,
    )
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
