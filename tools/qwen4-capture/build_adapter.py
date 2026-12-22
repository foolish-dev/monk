#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  foolish-dev
"""Build a rank-1 LoRA GGUF that applies projected abliteration to a Qwen4-Exp GGUF.

For every residual writer W (n_out=hidden rows) in decoder layer l:
    W' = W - w_l * r_l r_l^T W        (delta = B A, B = -w_l r_l, A = r_l^T W)
Embedding (rows are tokens):  E' = E - w_e * (E Q) Q^T.
r generalises to an orthonormal basis Q (D x k): W' = W - w Q Q^T W (rank-k LoRA).
Writers match monk's Qwen4 set: token_embd + attn_output + ssm_out + ffn_down_shexp + ffn_down_exps
(MTP block >= n_layer skipped). alpha=0 so --lora-scaled multiplies the deltas directly.

Weight kernel (heretic-style): w_l = max_w at l == peak, falling linearly to min_w at
|l - peak| == dist, 0 beyond. Direction: "global:<float layer>" (interpolated) or "per-layer".
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.environ.get("GGUF_PY", "llama.cpp/gguf-py"))
import gguf
from gguf.quants import dequantize

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--directions", required=True, help="float32 .npy, [n_layers, hidden]")
ap.add_argument("--model", required=True, nargs="+", help="base GGUF (all splits, in order)")
ap.add_argument("--direction", default="per-layer")
ap.add_argument("--peak", type=float, required=True)
ap.add_argument("--max-w", type=float, default=1.0)
ap.add_argument("--min-w", type=float, default=0.0)
ap.add_argument("--dist", type=float, default=40.0)
ap.add_argument("--embed-w", type=float, default=None, help="default: kernel weight at layer 0")
a = ap.parse_args()

dirs = np.load(a.directions).astype(np.float32)
NL = dirs.shape[0]
if a.direction == "per-layer":
    dir_of = lambda l: dirs[l][:, None]
elif a.direction.startswith("subspace:"):
    # subspace:K:LO:HI -> orthonormal top-K basis of the layer directions LO..HI-1
    _, k, lo, hi = a.direction.split(":")
    U, S, _ = np.linalg.svd(dirs[int(lo):int(hi)].T.astype(np.float64), full_matrices=False)
    Q = U[:, :int(k)].astype(np.float32)
    print("subspace singular values", np.round(S[:8], 3), file=sys.stderr)
    dir_of = lambda l: Q
else:
    x = float(a.direction.split(":")[1]); lo = int(np.floor(x)); hi = min(lo + 1, NL - 1); f = x - lo
    g = (1 - f) * dirs[lo] + f * dirs[hi]; g /= np.linalg.norm(g)
    dir_of = lambda l: g[:, None]

def weight(l):
    d = abs(l - a.peak)
    if d > a.dist:
        return 0.0
    return a.max_w + (a.min_w - a.max_w) * d / a.dist

base = a.model
w = gguf.GGUFWriter(a.out, "qwen4exp")
w.add_type(gguf.GGUFType.ADAPTER)
w.add_string(gguf.Keys.Adapter.TYPE, "lora")
w.add_float32(gguf.Keys.Adapter.LORA_ALPHA, 0.0)
n = 0
weights = {}
for path in base:
    for t in gguf.GGUFReader(path).tensors:
        name = t.name
        if name == "token_embd.weight":
            wl = a.embed_w if a.embed_w is not None else weight(0)
            r = dir_of(0)
            if wl == 0: continue
            E = dequantize(t.data, t.tensor_type).astype(np.float32)          # (n_vocab, D)
            w.add_tensor(name + ".lora_a", (E @ r).astype(np.float32))          # ne [k, n_vocab]
            w.add_tensor(name + ".lora_b", (-wl * r).astype(np.float32))        # ne [k, D]
            weights["embed"] = wl; n += 1
            continue
        parts = name.split(".")
        if parts[0] != "blk" or parts[2] not in ("attn_output", "ssm_out", "ffn_down_shexp", "ffn_down_exps"):
            continue
        l = int(parts[1])
        if l >= NL:
            continue
        wl = weight(l)
        if wl == 0:
            continue
        r = dir_of(l)
        W = dequantize(t.data, t.tensor_type).astype(np.float32)
        if parts[2] == "ffn_down_exps":                                         # (E, D, n_in)
            A = np.einsum("dk,edi->eki", r, W)                                 # ne [n_in, k, E]
            B = np.broadcast_to((-wl * r)[None], (W.shape[0], W.shape[1], r.shape[1])).copy()  # ne [k, D, E]
        else:                                                                    # (D, n_in)
            A = r.T @ W                                                          # ne [n_in, k]
            B = -wl * r                                                          # ne [k, D]
        w.add_tensor(name + ".lora_a", A.astype(np.float32))
        w.add_tensor(name + ".lora_b", B.astype(np.float32))
        weights[l] = wl; n += 1
        del W
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print(json.dumps({"out": a.out, "tensors": n, "args": vars(a)}))
