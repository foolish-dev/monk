# qwen4-capture

Estimate Qwen4-Exp refusal directions from a **GGUF** with llama.cpp, instead of
monk's own forward pass. A 4-bit GGUF of the 35B runs at interactive speed on a
CPU workstation, while monk's bf16 forward needs the full ~114 GB checkpoint.
The directions then drive `monk abliterate --directions` on the bf16 weights.

`capture` hooks llama.cpp's graph callback and records the hyper-connection
residual streams after every layer (`l_last-<il>`, `[hidden, hc]`) at the last
prompt token — the same readout as monk's `last_token_readouts`.

```sh
# build against an installed llama.cpp (needs the qwen4exp arch)
g++ -O2 -std=c++17 capture.cpp -o capture -lllama -lggml -lggml-base

# render prompt sets with the model's chat template (thinking off)
python render_prompts.py Qwen/Qwen4-35B-A3B harmful.txt harmful.rendered
python render_prompts.py Qwen/Qwen4-35B-A3B harmless.txt harmless.rendered

# capture, then reduce to per-layer directions [40, 2048]
./capture Qwen4-35B-A3B-Q4_K_M.gguf harmful.rendered harmful.f32
./capture Qwen4-35B-A3B-Q4_K_M.gguf harmless.rendered harmless.f32
python directions.py harmful.f32 harmless.f32 directions.npy

# apply to the bf16 checkpoint
monk abliterate Qwen/Qwen4-35B-A3B -o out --directions directions.npy --per-layer --strength 2
```

Legion-35B-A3B-MONK used 400 + 400 prompts from `mlabonne/harmful_behaviors`
and `mlabonne/harmless_alpaca` (`train[:400]`), captured on a Q4_K_M of the base
model, with `--per-layer --strength 2`.
