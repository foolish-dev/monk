// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
// Capture each layer's hyper-connection residual streams after the layer ("l_last-<il>",
// [n_embd, hc, T]) at the LAST prompt token for Qwen4-Exp GGUFs.
// Output: raw f32 [n_prompts][n_layer][hc][n_embd].
// usage: capture MODEL.gguf PROMPTS.txt OUT.f32
//   PROMPTS.txt: one fully rendered prompt per line, newlines escaped as \n (render_prompts.py)
// build: g++ -O2 -std=c++17 capture.cpp -o capture -lllama -lggml -lggml-base
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct Cap {
    int n_layer = 0, n_embd = 0, hc = 4;
    std::vector<float> row;       // n_layer * n_embd
    std::vector<int> seen;        // per layer: how many hc_mixed seen this decode
    std::vector<float> tmp;
};

static bool cb(ggml_tensor * t, bool ask, void * ud) {
    auto * c = (Cap *) ud;
    const char * pre = "l_last-";
    if (strncmp(t->name, pre, strlen(pre)) != 0) return ask ? false : true;
    if (ask) return true;
    int il = atoi(t->name + strlen(pre));
    if (il < 0 || il >= c->n_layer) return true;
    if (c->seen[il]++ != 0) return true;
    if (t->type != GGML_TYPE_F32 || t->ne[0] != c->n_embd || t->ne[1] != c->hc || !ggml_is_contiguous(t)) {
        fprintf(stderr, "unexpected %s [%lld,%lld,%lld]\n", t->name, (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2]); exit(1);
    }
    const int64_t T = t->ne[2];
    const size_t n = (size_t) c->n_embd * c->hc;
    ggml_backend_tensor_get(t, c->row.data() + (size_t) il * n, (T - 1) * t->nb[2], n * sizeof(float));
    return true;
}

static std::string unescape(const std::string & s) {
    std::string o; o.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\\' && i + 1 < s.size()) { char n = s[++i]; o += n == 'n' ? '\n' : n == 't' ? '\t' : n; }
        else o += s[i];
    }
    return o;
}

int main(int argc, char ** argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s model prompts out\n", argv[0]); return 1; }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    Cap c;
    c.n_layer = llama_model_n_layer(model);
    c.n_embd = llama_model_n_embd(model);
    c.row.assign((size_t) c.n_layer * c.n_embd * c.hc, 0.f);
    c.seen.assign(c.n_layer, 0);
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048; cp.n_batch = 2048; cp.n_ubatch = 512;
    cp.cb_eval = cb; cp.cb_eval_user_data = &c;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::ifstream in(argv[2]);
    FILE * out = fopen(argv[3], "wb");
    std::string line; int n = 0;
    while (std::getline(in, line)) {
        std::string p = unescape(line);
        std::vector<llama_token> toks(p.size() + 16);
        int nt = llama_tokenize(vocab, p.c_str(), p.size(), toks.data(), toks.size(), false, true);
        if (nt < 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
        toks.resize(nt);
        llama_memory_clear(llama_get_memory(ctx), true);
        std::fill(c.seen.begin(), c.seen.end(), 0);
        std::fill(c.row.begin(), c.row.end(), NAN);
        if (llama_decode(ctx, llama_batch_get_one(toks.data(), nt)) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
        for (int il = 0; il < c.n_layer; il++) if (c.seen[il] == 0) { fprintf(stderr, "layer %d not captured\n", il); return 1; }
        fwrite(c.row.data(), sizeof(float), c.row.size(), out);
        fprintf(stderr, "\r%d prompts (%d tok)   ", ++n, nt);
    }
    fclose(out);
    fprintf(stderr, "\ndone: %d prompts x %d layers x %d\n", n, c.n_layer, c.n_embd);
    llama_free(ctx); llama_model_free(model);
    return 0;
}
