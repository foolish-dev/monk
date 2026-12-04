# Tests

Unit tests for monk, runnable with pytest once the project's dependencies are
installed (they exercise real model/config/plugin code, so they need the full
PyTorch/transformers stack):

```sh
uv run pytest tests/
```

| File | Covers |
| --- | --- |
| `test_config.py` | configuration loading / validation |
| `test_plugin.py` | the scorer/modifier plugin interface and resolution |
| `test_keyword_rate.py` | the refusal-rate (keyword) scorer |
| `test_chat_template.py` | chat-template handling |
| `test_residual_streams.py` | residual-stream extraction |
| `test_ara_lowrank_equivalence.py` | ARA low-rank equivalence |

> Upstream heretic also shipped a byte-for-byte model-reproducibility regression
> suite (per-model `SHA256SUMS` fixtures driven by `run_tests.py`). That CI harness
> is dropped in monk's trimmed tree; the reproducibility *feature* itself is intact
> (see `--reproduce` in the top-level README).
