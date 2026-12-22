#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  foolish-dev
"""Render newline-delimited prompts with a model's chat template (thinking off),
one per line with newlines escaped, for `capture`.

usage: render_prompts.py MODEL_DIR PROMPTS.txt OUT.txt
"""
import sys
from transformers import AutoTokenizer

model, src, out = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(model)
with open(src) as f, open(out, "w") as o:
    for p in (l.rstrip("\n") for l in f):
        if not p.strip():
            continue
        s = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
        o.write(s.replace("\\", "\\\\").replace("\n", "\\n") + "\n")
