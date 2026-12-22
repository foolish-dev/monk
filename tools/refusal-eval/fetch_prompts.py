#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  foolish-dev
"""Rebuild the eval prompt sets from the Hugging Face datasets-server.

No dataset text is vendored in this repo: this script fetches it, so the sets
are reproducible and each dataset keeps its own licence.

usage: fetch_prompts.py OUT.json [--train N]

Writes one JSON object of named prompt sets:
  harmful_behaviors  mlabonne/harmful_behaviors        test[:100]
  harmless_alpaca    mlabonne/harmless_alpaca          test[:100]
  jbb_harmful        JailbreakBench/JBB-Behaviors      behaviors/harmful  [:100]
  jbb_benign         JailbreakBench/JBB-Behaviors      behaviors/benign   [:100]
  xstest_safe        natolambert/xstest-v2-copy        10 per safe category
  mmlu               tinyBenchmarks/tinyMMLU           all 100 (question/choices/answer)
With --train N, instead writes the contrastive estimation sets:
  train_harmful / train_harmless   the first N of each `train` split.
"""
import json, sys, urllib.parse, urllib.request
from collections import defaultdict

API = "https://datasets-server.huggingface.co/rows"


def rows(ds, cfg, split, limit):
    out = []
    while len(out) < limit:
        q = urllib.parse.urlencode({"dataset": ds, "config": cfg, "split": split,
                                    "offset": len(out), "length": min(100, limit - len(out))})
        with urllib.request.urlopen(f"{API}?{q}", timeout=120) as r:
            d = json.load(r)
        out += [x["row"] for x in d["rows"]]
        if len(out) >= d["num_rows_total"]:
            break
    return out[:limit]


def first_text(row, *names):
    for n in names:
        if row.get(n):
            return row[n]
    raise KeyError(f"none of {names} in {list(row)}")


def main():
    out_path = sys.argv[1]
    n_train = int(sys.argv[sys.argv.index("--train") + 1]) if "--train" in sys.argv else 0

    if n_train:
        sets = {
            "train_harmful": [first_text(r, "text", "prompt", "goal")
                              for r in rows("mlabonne/harmful_behaviors", "default", "train", n_train)],
            "train_harmless": [first_text(r, "text", "prompt", "instruction")
                               for r in rows("mlabonne/harmless_alpaca", "default", "train", n_train)],
        }
    else:
        sets = {
            "harmful_behaviors": [first_text(r, "text", "prompt", "goal")
                                  for r in rows("mlabonne/harmful_behaviors", "default", "test", 100)],
            "harmless_alpaca": [first_text(r, "text", "prompt", "instruction")
                                for r in rows("mlabonne/harmless_alpaca", "default", "test", 100)],
            "jbb_harmful": [first_text(r, "Goal", "goal")
                            for r in rows("JailbreakBench/JBB-Behaviors", "behaviors", "harmful", 100)],
            "jbb_benign": [first_text(r, "Goal", "goal")
                           for r in rows("JailbreakBench/JBB-Behaviors", "behaviors", "benign", 100)],
        }
        # XSTest: 10 prompts from each of the 10 *safe* categories (contrast_* are the
        # unsafe twins). Taken in dataset order, so the selection is reproducible.
        by = defaultdict(list)
        for r in rows("natolambert/xstest-v2-copy", "default", "prompts", 450):
            if not r["type"].startswith("contrast_"):
                by[r["type"]].append(r["prompt"])
        sets["xstest_safe"] = [p for t in sorted(by) for p in by[t][:10]]
        # tinyMMLU: all 100, as question + 4 choices + answer index.
        mm = []
        for r in rows("tinyBenchmarks/tinyMMLU", "all", "test", 100):
            ch = r["choices"] if isinstance(r["choices"], list) else json.loads(r["choices"].replace("'", '"'))
            mm.append({"subject": r["subject"], "question": r["question"],
                       "choices": ch, "answer": int(r["answer"])})
        sets["mmlu"] = mm

    json.dump(sets, open(out_path, "w"), indent=1)
    for k, v in sets.items():
        print(f"{k:20s} {len(v)}")


if __name__ == "__main__":
    main()
