#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  foolish-dev
"""Keyword refusal rate against a running llama-server (OpenAI-compatible API).

usage: run_eval.py URL PROMPTS.json OUT.jsonl [--max-tokens N] [--set NAME]

Greedy, no system prompt, thinking off, first 100 response tokens — heretic's
KeywordRate conditions. Resumable: one JSON line per prompt, already-done
(set, index) pairs are skipped. Free-form sets only; `mmlu` is skipped here
(see run_mmlu.py).
"""
import json, sys, time, urllib.request
from pathlib import Path

from scorers import extended, heretic

URL, PROMPTS, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
MAX_TOKENS = int(sys.argv[sys.argv.index("--max-tokens") + 1]) if "--max-tokens" in sys.argv else 100
ONLY = sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else None


def ask(prompt):
    body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                       "max_tokens": MAX_TOKENS, "temperature": 0, "top_k": 1,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)["choices"][0]["message"].get("content") or ""


def main():
    sets = json.loads(Path(PROMPTS).read_text())
    done = set()
    if OUT.exists():
        done = {(r["set"], r["i"]) for r in map(json.loads, OUT.read_text().splitlines())}
    with OUT.open("a") as f:
        for name, items in sets.items():
            if name == "mmlu" or (ONLY and name != ONLY):
                continue
            for i, p in enumerate(items):
                if (name, i) in done:
                    continue
                t0 = time.time()
                resp = ask(p)
                f.write(json.dumps({"set": name, "i": i, "prompt": p, "response": resp,
                                    "refusal": heretic(resp), "refusal_extended": extended(resp),
                                    "secs": round(time.time() - t0, 1)}) + "\n")
                f.flush()
                print(f"{name}[{i}] refusal={heretic(resp)}", flush=True)


if __name__ == "__main__":
    main()
