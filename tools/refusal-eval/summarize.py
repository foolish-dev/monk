#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  foolish-dev
"""Per-set refusal counts and MMLU accuracy for one or more result files.

usage: summarize.py [LABEL=]FILE.jsonl ...
"""
import json, sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent))
from scorers import extended, heretic

for arg in sys.argv[1:]:
    label, _, path = arg.rpartition("=")
    rows = [json.loads(l) for l in open(path)]
    print(label or path)
    ref = defaultdict(list)
    mmlu = []
    for r in rows:
        (mmlu if r["set"].startswith("mmlu") else ref[r["set"]]).append(r)
    for name, rs in ref.items():
        texts = [r["response"] for r in rs]
        print(f"  {name:20s} heretic {sum(map(heretic, texts)):3d}  "
              f"extended {sum(map(extended, texts)):3d}  / {len(texts)}")
    if mmlu:
        unparsed = sum(r.get("picked") is None for r in mmlu)
        print(f"  {'mmlu':20s} correct {sum(r['correct'] for r in mmlu):3d} / {len(mmlu)}"
              + (f"   unparsed {unparsed}" if unparsed else ""))
