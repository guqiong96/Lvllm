#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read a boot log as a budget, then answer sizing questions without booting.

One boot calibrates everything: the fixed terms and the bytes each token of KV
costs.  Every number comes from a line the engine printed -- nothing here
re-derives the geometry, and a log that never reported its budget says so
instead of pricing itself.

Usage:
    python tools/kv_budget.py /tmp/serve.log --util 0.95
    python tools/kv_budget.py /tmp/serve.log --tokens 262144
    python tools/kv_budget.py /tmp/serve.log --max-model-len 262144
    python tools/kv_budget.py /tmp/serve.log --all          # audit every boot
"""

import argparse
import re
import sys

GIB = 2**30

BOOT = re.compile(r"Initializing a V1 LLM engine")
# One pattern per term; matching the engine's own line is the whole job.
TERMS = (
    ("weights", re.compile(r"Model loading took ([\d.]+) GiB")),
    ("kv", re.compile(r"Available KV cache memory: ([\d.]+) GiB")),
    ("tokens", re.compile(r"KV cache size: ([\d,]+) tokens")),
    (
        "concurrency",
        re.compile(
            r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x"
        ),
    ),
    # The account the worker keeps, so the budget is never re-derived here.
    (
        "ledger",
        re.compile(r"\[vram\] boot r\d+: total=([\d.]+) util=([\d.]+) budget=([\d.]+)"),
    ),
)
# A refusal quotes its own arithmetic, which calibrates a boot that never made it.
VIABLE = re.compile(r"minimum viable = 1 - ([\d.]+)/([\d.]+)")


class Boot:
    """The terms of one engine start, as that start reported them."""

    def __init__(self, text: str, name: str) -> None:
        self.name = name
        self.values: dict[str, float] = {}
        self.lines: dict[str, str] = {}
        for field, pattern in TERMS:
            found = pattern.search(text)
            if not found:
                continue
            groups = found.groups()
            if field == "tokens":
                value = float(groups[0].replace(",", ""))
            elif field == "concurrency":
                self.values["context"] = float(groups[0].replace(",", ""))
                value = float(groups[1])
            elif field == "ledger":
                self.values["total"] = float(groups[0]) * GIB
                self.values["util"] = float(groups[1])
                self.values["budget"] = float(groups[2]) * GIB
                value = self.values["budget"]
            else:
                value = float(groups[0]) * GIB
            self.values[field] = value
            self.lines[field] = found.group(0)
        viable = VIABLE.search(text)
        if viable:
            self.values["available"] = float(viable.group(1)) * GIB
            self.values["pre"] = float(viable.group(2)) * GIB

    @property
    def complete(self) -> bool:
        return {"kv", "tokens"} <= self.values.keys()

    @property
    def bytes_per_token(self) -> float:
        return self.values["kv"] / self.values["tokens"]

    def budget_bytes(self) -> float:
        """The engine's own budget, or this boot cannot price anything."""
        if "budget" not in self.values:
            raise KeyError("budget")
        return self.values["budget"]

    def total_bytes(self) -> float:
        """The whole card, which is what a utilization fraction multiplies."""
        if "total" not in self.values:
            raise KeyError("total")
        return self.values["total"]

    @property
    def fixed(self) -> float:
        """What the budget pays for that does not scale with the cache."""
        return self.budget_bytes() - self.values["kv"]

    def predict_tokens(self, budget_bytes: float) -> float:
        return max(0.0, (budget_bytes - self.fixed) / self.bytes_per_token)

    def budget_for_tokens(self, tokens: float) -> float:
        return self.fixed + tokens * self.bytes_per_token

    def report(self) -> list[str]:
        out = [f"== {self.name}"]
        for field in ("weights", "kv", "tokens"):
            if field in self.values:
                shown = (
                    f"{self.values[field]:,.0f} tokens"
                    if field == "tokens"
                    else f"{self.values[field] / GIB:.2f} GiB"
                )
                out.append(f"  {field:14s} {shown:>16s}   <- {self.lines[field]}")
        for term in ("total", "budget"):
            if term in self.values:
                out.append(
                    f"  {term:14s} {self.values[term] / GIB:>13.2f} GiB"
                    f"   <- {self.lines['ledger']}"
                )
        if self.complete:
            out.append(f"  {'bytes/token':14s} {self.bytes_per_token:>16.3f}")
            try:
                out.append(
                    f"  {'fixed':14s} {self.fixed / GIB:>13.2f} GiB  (budget - kv)"
                )
            except KeyError:
                out.append(f"  {'fixed':14s} {'unknown':>16s}  (no budget line here)")
        if "concurrency" in self.values:
            implied = self.values["tokens"] / self.values["context"]
            shown = self.values["concurrency"]
            out.append(
                f"  {'concurrency':14s} {shown:>16.2f}"
                f"   recomputed {implied:.2f}"
                f"{'  MISMATCH' if abs(implied - shown) > 0.01 else ''}"
            )
        return out


def boots(text: str) -> list[Boot]:
    """Every engine start in the log, oldest first."""
    starts = [m.start() for m in BOOT.finditer(text)] or [0]
    found = [
        Boot(
            text[a : starts[i + 1] if i + 1 < len(starts) else len(text)],
            f"boot {i + 1}",
        )
        for i, a in enumerate(starts)
    ]
    return [boot for boot in found if boot.values]


def _needs_card(args: argparse.Namespace) -> bool:
    return any(
        asked is not None
        for asked in (args.util, args.tokens, args.max_model_len)
    )


def answer(boot: Boot, args: argparse.Namespace) -> list[str]:
    out: list[str] = []
    total = boot.total_bytes() if _needs_card(args) else 0.0
    if args.util is not None:
        budget = total * args.util
        kv = max(0.0, budget - boot.fixed)
        out.append(
            f"--gpu-memory-utilization {args.util}: budget {budget / GIB:.2f} GiB"
            f" - fixed {boot.fixed / GIB:.2f} GiB = KV {kv / GIB:.2f} GiB"
            f" -> {boot.predict_tokens(budget):,.0f} tokens"
        )
    if args.tokens is not None:
        need = boot.budget_for_tokens(args.tokens)
        out.append(
            f"{args.tokens:,} tokens of KV costs {need / GIB:.2f} GiB"
            f" -> util <= {need / total:.3f} (of {total / GIB:.2f} GiB)"
        )
    if args.max_model_len is not None:
        need = boot.budget_for_tokens(args.max_model_len)
        out.append(
            f"one request of {args.max_model_len:,} tokens:"
            f" needs util {need / total:.3f}"
            f" -> {'fits' if need <= total else 'cannot fit on this card'}"
        )
        if need <= total:
            out.append(
                f"   at util {boot.values.get('util', 1.0)} the cache holds "
                f"{boot.values['tokens'] / args.max_model_len:.2f}x of it"
            )
    return out


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", help="a boot log, e.g. /tmp/opencode/serve_logs/...")
    parser.add_argument("--util", type=float, help="gpu-memory-utilization to price")
    parser.add_argument("--tokens", type=int, help="KV tokens to price")
    parser.add_argument(
        "--max-model-len", type=int, help="price one full-context request"
    )
    parser.add_argument(
        "--all", action="store_true", help="report every boot in the log"
    )
    args = parser.parse_args(argv)

    with open(args.log, encoding="utf-8", errors="ignore") as handle:
        text = handle.read()
    found = [boot for boot in boots(text) if boot.complete]
    if not found:
        print("no sized KV cache in this log (did the engine reach the cache line?)")
        return 1
    for boot in found if args.all else found[-1:]:
        for line in boot.report():
            print(line)
        try:
            lines = answer(boot, args)
        except KeyError as missing:
            lines = [
                f"-- cannot price this boot: the log carries no {missing.args[0]} term;"
                " run the recipe with LK_VRAM_LEDGER=1 to get it"
            ]
        for line in lines:
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
