#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  foolish-dev
"""Per-layer refusal directions in Qwen4 residual-stream space, for `monk --directions`.

Inputs are `capture` outputs, [N, layers, hc, hidden] float32: the hc residual
streams after each layer at the last prompt token. Writers add the same block
output to every stream (scaled per stream), so one hidden-size direction per layer:
r_l = sum over streams of (mean harmful - mean harmless), projected orthogonal to
the normalized harmless stream-sum mean (Projected Abliteration), normalized.

usage: directions.py HARMFUL.f32 HARMLESS.f32 OUT.npy [--layers 40 --hc 4 --hidden 2048]
"""
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("harmful"); ap.add_argument("harmless"); ap.add_argument("out")
ap.add_argument("--layers", type=int, default=40)
ap.add_argument("--hc", type=int, default=4)
ap.add_argument("--hidden", type=int, default=2048)
a = ap.parse_args()
L, HC, D = a.layers, a.hc, a.hidden
h = np.memmap(a.harmful, dtype=np.float32, mode="r").reshape(-1, L, HC, D)
b = np.memmap(a.harmless, dtype=np.float32, mode="r").reshape(-1, L, HC, D)
print("prompts:", h.shape[0], b.shape[0])
dirs = np.zeros((L, D), np.float32)
for l in range(L):
    hl, bl = h[:, l].astype(np.float64), b[:, l].astype(np.float64)
    dk = hl.mean(0) - bl.mean(0)
    r = dk.sum(0)
    g = bl.sum(1).mean(0); g /= np.linalg.norm(g)
    r = r - (r @ g) * g; r /= np.linalg.norm(r)
    dirs[l] = r
    ph, pb = hl.sum(1) @ r, bl.sum(1) @ r
    sep = (ph.mean() - pb.mean()) / np.sqrt(0.5 * (ph.var() + pb.var()))
    print(f"layer {l:2d}  separation {sep:6.2f} sd")
np.save(a.out, dirs)
