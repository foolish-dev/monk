<div align="center">

<img src="assets/banner.png" alt="Monk — training-free language-model modification" width="820">

# Monk

### Training-free language model modification

**Remove censorship**, suppress slop, reduce sycophancy, and more —
all in an afternoon, on your own hardware.

</div>

-----

> **Monk is a distilled, rebranded fork of [heretic](https://github.com/p-e-w/heretic)**
> by Philipp Emanuel Weidmann (`p-e-w`), continued under the same AGPL-3.0 license.
> Upstream heretic was archived by its author; monk keeps the tool alive and trimmed.
> All of the abliteration science and the original implementation are pew's work — see
> [Acknowledgments](#acknowledgments) and [Citation](#citation). This fork renames the
> package/CLI to `monk` and drops the upstream project's CI fixtures and community
> infrastructure; the engine itself is unchanged.

## Modify any LLM that you can run on your hardware

Monk lets you *modify,* rather than merely run, language models. It does not perform
expensive training; instead it uses a collection of mathematical techniques to steer
behavior based on contrasting example prompts and matching scorers.

Depending on the configuration, monk can:

* **Suppress refusals / remove censorship** (the [default action](/config.default.toml))
* Reduce slop ([`config.noslop.toml`](/config.noslop.toml))
* Reduce humor ([`config.nohumor.toml`](/config.nohumor.toml))
* Reduce sycophancy ([`config.nosyco.toml`](/config.nosyco.toml))
* Alter emotional alignment ([`config.emotions.toml`](/config.emotions.toml))
* Shorten response length ([`config.terse.toml`](/config.terse.toml))

Using monk does not require understanding how language models work internally. It
supports most dense models, including many multimodal models, several MoE architectures,
and many modern hybrid models. It also supports on-the-fly 4-bit quantization with
bitsandbytes (set `quantization` to `bnb_4bit`) to cut the VRAM needed to process a model.

## Usage

Prepare a Python 3.10+ environment with PyTorch 2.6+ installed as appropriate for your
hardware, then:

```sh
pip install -U monk-llm
monk Qwen/Qwen3-4B-Instruct-2507
```

Or, from a checkout: `uv run monk Qwen/Qwen3-4B-Instruct-2507`.

Replace the model id with whatever you want to process. **By default, monk performs
censorship removal (refusal suppression).** For anything else, pick one of the config
files above or write your own; see [`config.default.toml`](/config.default.toml) for all
options. Monk loads `config.toml` from the working directory by default, or the path in
the `MONK_CONFIG_FILE` environment variable.

At the start of a run, monk benchmarks the system to pick an optimal batch size. On an
RTX 3090, processing Qwen3-4B-Instruct-2507 with the default config takes ~30–40 minutes.
When it finishes you can save the model, upload it to Hugging Face, chat with it to test
it, run standard benchmarks, or any combination.

## Scorer plugins

Monk steers model behavior by optimizing one or more scores, computed by scorer plugins.
Write your own by inheriting the `Scorer` ABC in [`scorer.py`](/src/monk/scorer.py); the
only required method is `get_score`. By default monk scores by refusal rate
([`keyword_rate.py`](/src/monk/scorers/keyword_rate.py)) and KL divergence
([`kl_divergence.py`](/src/monk/scorers/kl_divergence.py)); more live in the
[`scorers` directory](/src/monk/scorers/). Scorers are configured via the `scorers`
setting in the [main config](/config.default.toml); any number can be co-optimized. A
plugin path is either a qualified import path (`pkg.module.MyScorer`) or a file path
(`path/to/plugin.py:MyScorer`) — you don't have to modify the package to use your own.

## How monk works

Monk combines a pluggable modifier (interface in [`modifier.py`](/src/monk/modifier.py))
with a TPE hyperparameter optimizer powered by [Optuna](https://optuna.org/). It ships
two modifiers:

* **Arbitrary-Rank Ablation (ARA)** — the default, developed for heretic. Overview in the
  [original pull request](https://github.com/p-e-w/heretic/pull/211); implementation in
  [`ara.py`](/src/monk/modifiers/ara.py).
* **Directional ablation ("abliteration")** — the classic refusal-suppression method
  ([Arditi et al. 2024](https://arxiv.org/abs/2406.11717)), with a flexible ablation
  weight kernel and support for projected abliteration and norm preservation (MPOA).
  Code in [`abliteration.py`](/src/monk/modifiers/abliteration.py).

Use the `modifiers` setting to switch between them (one modifier per run).

## Reproducibility

Monk can create *reproducible models* whose repositories carry everything needed to
rebuild a byte-for-byte identical model (given an identical environment). When uploading
to Hugging Face, monk offers to include a `reproduce/` folder with a `reproduce.json`
manifest. Reproduce one with:

```sh
monk --reproduce path/to/reproduce.json
```

Monk checks your environment against the original, flags mismatches, and skips the
multi-hour compute. Fetch local copies of published manifests with:

```sh
monk --collect-reproducibles path/to/target/folder/
```

## Prior art

Abliteration implementations that predate heretic (which monk forks):

* [AutoAbliteration](https://huggingface.co/posts/mlabonne/714992455492422)
* [abliterator.py](https://github.com/FailSpy/abliterator)
* [wassname's Abliterator](https://github.com/wassname/abliterator)
* [ErisForge](https://github.com/Tsadoq/ErisForge)
* [Removing refusals with HF Transformers](https://github.com/Sumandora/remove-refusals-with-transformers)
* [deccp](https://github.com/AUGMXNT/deccp)

heretic — and therefore monk — was written from scratch and does not reuse code from
those projects.

## Acknowledgments

The development of the upstream tool (heretic) was informed by:

* [The original abliteration paper *(Arditi et al. 2024)*](https://arxiv.org/abs/2406.11717)
* [Maxime Labonne's article on abliteration](https://huggingface.co/blog/mlabonne/abliteration)
* Jim Lai's articles on ["projected abliteration"](https://huggingface.co/blog/grimjim/projected-abliteration)
  and ["norm-preserving biprojected abliteration"](https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration)
* Thousands of interactions with the community

## Citation

Monk is a rebranded fork; please cite the original work, heretic:

```bibtex
@misc{heretic,
  author = {Weidmann, Philipp Emanuel},
  title = {Heretic: Training-free language model modification},
  year = {2025},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/p-e-w/heretic}}
}
```

## License

Copyright &copy; 2025-2026  Philipp Emanuel Weidmann (<pew@worldwidemann.com>) + contributors

Monk is a fork of heretic and is distributed under the same license. This program is free
software: you can redistribute it and/or modify it under the terms of the GNU Affero
General Public License as published by the Free Software Foundation, either version 3 of
the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
See the GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License along with this
program. If not, see <https://www.gnu.org/licenses/>.

**By contributing to this project, you agree to release your contributions under the same
license.**
