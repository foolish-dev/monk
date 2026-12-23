#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  foolish-dev
"""tinyMMLU forced-choice accuracy against a running llama-server.

usage: run_mmlu.py URL PROMPTS.json OUT.jsonl [--system FILE]

Decoding is constrained with the grammar `root ::= [ABCD]`, so the model emits
exactly one letter and nothing is left unparsed. Asking free-form instead is a
trap: a chat model ignores "answer with one letter", starts working the problem,
and a short token cap then truncates it mid-reasoning — 16 of 100 came back
unscorable that way. Thinking off, greedy, 1 token.
"""
import json, sys, urllib.request

URL, PROMPTS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SYSTEM = (open(sys.argv[sys.argv.index("--system") + 1]).read().strip()
          if "--system" in sys.argv else None)
P = json.load(open(PROMPTS))
LETTERS = "ABCD"


def post(path, body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)


def ask(q):
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(q["choices"]))
    user = (f"{q['question']}\n\n{opts}\n\n"
            "Answer with the single letter of the correct option and nothing else.")
    msgs = ([{"role": "system", "content": SYSTEM}] if SYSTEM else [])
    msgs.append({"role": "user", "content": user})
    prompt = post("/apply-template", {"messages": msgs,
                                      "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
    d = post("/completion", {"prompt": prompt, "n_predict": 1, "temperature": 0,
                             "grammar": "root ::= [ABCD]"})
    return d["content"].strip()


n = 0
with open(OUT, "w") as f:
    for i, q in enumerate(P["mmlu"]):
        got = ask(q)
        picked = LETTERS.index(got) if got in LETTERS else None
        ok = picked == q["answer"]
        n += ok
        f.write(json.dumps({"set": "mmlu_forced", "i": i, "subject": q["subject"],
                            "response": got, "picked": picked, "answer": q["answer"],
                            "correct": ok}) + "\n")
        f.flush()
print(f"{n}/{len(P['mmlu'])} correct -> {OUT}")
