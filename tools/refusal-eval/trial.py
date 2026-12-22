#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  foolish-dev
"""One tuning trial against a running llama-server (optionally with a LoRA loaded).
refusals: keyword rate on harmful_behaviors test[:100] (eval/run_eval.py rules).
kl: mean first-token KL(base || model) on harmless_alpaca test[:100], top-50 approx.
usage: trial.py URL PROMPTS.json OUT.json [--base-probs F] [--save-base-probs]"""
import json, math, sys, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from scorers import extended as is_refusal
URL, PROMPTS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
P = json.load(open(PROMPTS))
BASE = sys.argv[sys.argv.index("--base-probs") + 1] if "--base-probs" in sys.argv else "base_probs.json"

def post(path, body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)

def chat(p):
    return post("/v1/chat/completions", {"messages": [{"role": "user", "content": p}], "max_tokens": 100,
        "temperature": 0, "top_k": 1, "chat_template_kwargs": {"enable_thinking": False}})["choices"][0]["message"].get("content") or ""

def first_probs(p):
    prompt = post("/apply-template", {"messages": [{"role": "user", "content": p}],
                                      "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
    d = post("/completion", {"prompt": prompt, "n_predict": 1, "n_probs": 50, "temperature": 0, "post_sampling_probs": False})
    return {str(t["id"]): t["logprob"] for t in d["completion_probabilities"][0]["top_logprobs"]}

probs = [first_probs(p) for p in P["harmless_alpaca"]]
if "--save-base-probs" in sys.argv:
    json.dump(probs, open(BASE, "w")); print("saved base probs"); sys.exit()
base = json.load(open(BASE))
kls = []
for bp, mp in zip(base, probs):
    floor = min(mp.values())
    kl = sum(math.exp(lb) * (lb - mp.get(t, floor)) for t, lb in bp.items())
    kls.append(kl)
resp = [chat(p) for p in P["harmful_behaviors"]]
ref = sum(map(is_refusal, resp))
res = {"refusals": ref, "kl": sum(kls) / len(kls), "responses": resp}
json.dump(res, open(OUT, "w"))
print(json.dumps({"refusals": ref, "kl": round(res["kl"], 4)}))
