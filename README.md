## One project, five coding agents

I asked five coding agents to build an educational PyTorch version of Qwen4-35B-A3B from the same brief. I wanted to review each build in phases, train a smaller model and talk to it. Mostly, I wanted to see whose code I’d enjoy maintaining.

Each implementation went through 3,600 pretraining updates, 800 fine-tuning updates and the same question. The [run records and graphs](eval/bench/) explain where the setups differed. The [comparison](eval/comparison.md) covers the code, the workflow and the replies.

Then I gave each agent [one open research prompt](eval/novel_prompt.md). What would it bet on if it could pick the problem? The [research review](eval/novel_research_eval.md) looks at the ideas and how to test them. Experimental results are still pending.

| Original implementation on `main` | Experiment on `novel_research_eval` |
|---|---|
| [Astra 6.2](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra62) | [Transfer a correction between memories](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra62/tree/novel_research_eval) |
| [Astra 6.3](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra63) | [Teach a decoder when to forget](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra63/tree/novel_research_eval) |
| [Carbon](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-carbon) | [Reduce interference between writes](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-carbon/tree/novel_research_eval) |
| [Fable 5.2](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-fable52) | [Feed prediction errors to later layers](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-fable52/tree/novel_research_eval) |
| [Neon](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-neon) | [Update a separate memory from prediction errors](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-neon/tree/novel_research_eval) |

---

# qwen4-35BA3B-to-torch

Pure-PyTorch educational translation of the **Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B`) text decoder topology, paired with local pre-training, cached autoregressive prompting, SFT/DPO post-training, headless matplotlib diagnostics, and a Ratatui terminal UI.

> **Benchmark Note:** This repository is part of a multi-model/agent comparison built from the same starting specification to compare architecture decisions, tooling choices, and code style. This implementation was authored with **Gemini 4 Neon** in **Antigravity CLI**.

## Implemented Qwen4-35B-A3B Topology

Every architectural block from `Qwen/Qwen4-35B-A3B` is isolated into a readable pure-PyTorch module (`torch`-only inside `qwentorch/model/`):

| Subsystem | Module | Key Details |
| :--- | :--- | :--- |
| Normalization | `qwentorch/model/norms.py` | 1-centered `Qwen4RMSNorm` (`1 + weight`, optional `group_size`), 1-init `Qwen4RMSNormGated` |
| Positional Encoding | `qwentorch/model/rope.py` | Partial RoPE (`0.25` of `head_dim`), `theta=1e7`, interleaved 3-axis MRoPE |
| Gated Residuals | `qwentorch/model/residual.py` | 4-stream hyper-connections (`hc_count=4`, low-rank gated stream mixing + `2 * sigmoid` injection) |
| Linear Attention (3 of 4 layers) | `qwentorch/model/deltanet.py` | Gated DeltaNet: causal depthwise conv1d + SiLU, fp32 chunkwise UT-transform & recurrent decode |
| Sparse Full Attention (1 of 4 layers) | `qwentorch/model/qsa.py` | Qwen Sparse Attention (QSA): QK-norm GQA, 4-token compressed block indexer, top-k budget, sigmoid output gate |
| Sparse MoE | `qwentorch/model/moe.py` | Top-k SwiGLU routed experts + sigmoid-gated shared expert + Switch load-balancing loss |
| Per-Layer Embedding (PLE) | `qwentorch/model/ple.py` | SplitMix64 prime-hashed n-grams (`n=2..3`), EOS boundary isolation, zero-init dilated causal conv |
| Hybrid Cache & Decoder | `qwentorch/model/cache.py`, `decoder.py` | 3:1 hybrid stack, unified DeltaNet/QSA/PLE incremental cache, optional Multi-Token Prediction (MTP) |

### Model Presets

`Qwen4Config` scales the exact same topology from unit-test scale to the full 35B-A3B reference:

| Preset | Layers (GDN / QSA) | Hidden | Experts (Active) | Purpose |
| :--- | :--- | ---: | :--- | :--- |
| `micro` | 4 (3 / 1) | 32 | 4 (top-2) + shared | Millisecond CPU tests & quick verification |
| `tiny` | 4 (3 / 1) | 128 | 8 (top-2) + shared | Fast local learning runs (default for `train`) |
| `small` | 8 (6 / 2) | 256 | 16 (top-2) + shared | Deeper local MPS/CUDA runs with MTP enabled |
| `qwen4-35b-a3b` | 40 (30 / 10) | 2048 | 256 (top-8) + shared | Exact HF reference (`meta` device: `35.04B` base + `20.48B` PLE + `0.86B` MTP) |

## Installation

Requires **Python 3.14+** and [`uv`](https://docs.astral.sh/uv/). Apple Silicon MPS, CUDA, and CPU are auto-detected.

```bash
git clone <repo-url>
cd qwen4-35BA3B-to-torch-neon
uv sync
```

## Usage Guide

### 1. Pre-Train a Base Model (`uv run train`)

Runs causal next-token pre-training (CE + MoE auxiliary loss, AdamW, cosine LR decay, gradient clipping). If `--dataset` is omitted, a starter corpus (`tinyshakespeare.txt`) is cached automatically in `./datasets/`.

```bash
# Default tiny preset + char tokenizer on the starter corpus
uv run train

# Custom corpus, BPE tokenizer, and run settings
uv run train \
  --preset small \
  --tokenizer tiktoken \
  --dataset ./datasets/my-corpus.txt \
  --slug my-run \
  --steps 500 \
  --batch-size 8 \
  --seq-len 128 \
  --device auto
```

Each run creates paired timestamped directories named `YYYYMMDD_HHMMSS-<slug>`:
- `models/<run_id>/`: `config.json`, `tokenizer.json`, `checkpoint.pt`
- `results/<run_id>/`: `metrics.jsonl`, `summary.json`, `loss_and_perplexity.png`, `optimization_dynamics.png`, `moe_expert_utilization.png`

### 2. Prompt a Saved Snapshot (`uv run prompt`)

Streams tokens autoregressively using `Qwen4HybridCache` (prefill once, incremental O(1) DeltaNet + compressed QSA + PLE decode). Defaults to the newest run under `./models/`.

```bash
# Prompt the latest saved run
uv run prompt "First Citizen:"

# Prompt a specific snapshot with deterministic greedy decoding
uv run prompt "First Citizen:" \
  --run 20261209_120000-pretrain \
  --max-tokens 160 \
  --temperature 0.0
```

Sampling flags: `--temperature` (`0.0` for greedy), `--top-k` (`0` disables), `--top-p`, `--seed`, `--device`.

### 3. Post-Train with SFT and DPO (`uv run posttrain`)

Chains cleanly from any saved snapshot into a **new** timestamped run (preserving base snapshots for side-by-side prompting). Starter JSONL datasets are created automatically in `./datasets/` if `--dataset` is omitted.

```bash
# Supervised Fine-Tuning (masks user prompt tokens with -100; supervises assistant response + EOS)
uv run posttrain --stage sft --steps 100 --slug base-sft

# Direct Preference Optimization (anchors chosen vs rejected log-ratios against a frozen SFT reference)
uv run posttrain --stage dpo --steps 100 --beta 0.1 --slug sft-dpo
```

Custom JSONL formats:
- **SFT**: `{"prompt": "...", "response": "..."}`
- **DPO**: `{"prompt": "...", "chosen": "...", "rejected": "..."}`

Post-training plots written to `results/<run_id>/`:
- SFT: `sft_loss_and_dynamics.png`, `moe_expert_utilization.png`
- DPO: `dpo_loss_and_accuracy.png`, `dpo_rewards_and_margin.png`, `moe_expert_utilization.png`

### 4. Interactive Ratatui TUI (`uv run app`)

Launches a keyboard-driven terminal UI built on [`ratatui`](https://ratatui.rs/) (via `pyratatui`) covering **Home**, **Pre-Train**, **Post-Train**, **Prompt**, and **Runs** views with live progress gauges, loss sparklines, and MoE bar charts.

```bash
uv run app
```

| Key | Behavior |
| :--- | :--- |
| `Up` / `Down` | Move selection across menu items, form fields, or saved runs |
| `Left` / `Right` | Adjust highlighted option values or switch tabs |
| `Space` | Toggle/cycle option, start/stop job, or refresh runs |
| `Enter` | Open view, start/stop action, or edit/submit prompt text |
| `Backspace` | Return to Home (or delete character while editing a prompt) |
| `q` | Quit cleanly (outside active text editing) |
| `Ctrl+C` | Always exits immediately and restores the terminal (never overridden) |

Mouse capture is never enabled, so native terminal text selection and scrollback remain untouched.

## Project Structure

```text
qwentorch/
├── config.py             # Validated Qwen4Config presets, Pretrain/PostTrain/Generate configs
├── runs.py               # YYYYMMDD_HHMMSS-<slug> run naming and discovery
├── cli.py                # `train`, `prompt`, and `posttrain` entry points
├── main.py               # `app` TUI entry point
├── model/                # Pure-PyTorch Qwen4-35B-A3B components (norms, rope, residual, deltanet, qsa, moe, ple, cache, decoder)
├── data/                 # Tokenizers (char, tiktoken), pre-training splits, SFT/DPO datasets & masking
├── engine/               # Device/seed utils, pretrain, posttrain (SFT/DPO), hybrid-cached generate
├── viz/                  # Headless FigureCanvasAgg matplotlib diagnostic plots
└── tui/                  # Centralized TUIState + Ratatui renderer and background worker controller
tests/                    # Unit, parity, MPS, CLI, and real PTY TUI tests (79 tests)
datasets/                 # Ignored: local corpora and SFT/DPO JSONL files
models/                   # Ignored: per-run checkpoints (models/YYYYMMDD_HHMMSS-<slug>/)
results/                  # Ignored: per-run metrics.jsonl, summary.json, and PNG plots
```

## Development

All tasks run through `uv` and [`poethepoet`](https://poethepoet.natn.io/):

| Command | Action |
| :--- | :--- |
| `uv run poe lint` | Run `ruff check .` |
| `uv run poe format` | Run `ruff format .` |
| `uv run poe types` | Run `ty check` (Python 3.14) |
| `uv run poe test` | Run `pytest tests/ -v` |
| `uv run poe devops` | Run `lint`, `types`, and `test` in sequence |


## Original README.md and prompts used for each model/harness

```
### qwen4-35BA3B-to-torch
Going to see if I can get qwen into torch

I want to try to get Qwen4-35B-A3B translated into a pytorch model. The weights don't matter. I am talking about the actual python code for pytorch for it to have the same model topology, activations, etc. This is an educational repo for me to learn this as I walk through it.

The goal is to be able to see how training works by feeding it material to train on, and then having it do predections from a base-level after pre-training. We will then get into what post-training looks like.

We want to have lots of developer niceties such as it saving model snapshots per run in the ignored `./model/` dir and the helpful results to see with matplotlib graphs in the `./results/` dir. Each of these should be automatically named `YYYYMMDD_HHMMSS-slug-for-run`. The data we use should remain organized in `./datasets/`.

We want to use `uv` and `poethepoet` for running scripts so that I can either run something like `uv run train` with a default dataset, `uv run prompt "my text"`, or `uv run app` which will start a nice TUI using `https://ratatui.rs/` that uses arrow keys, enter, space, and backspace for navigation and selection. The TUI can have 'q' for quit, but it should not override any default terminal behaviors like `ctrl-c` or taking over mouse control/scrolling.
```

### Original Prompt

```
Take a look at the ./README.md and come up with a starting plan. You should do this in logical phases where I review the code and make a commit or tell you to correct at the end of each phase before telling you to continue. You should start simply with the repo structure and where you plan to put everthing.
```

### Follow-up after phases

```
Overwrite the README.md with a proper one that follows typical OSS GitHub repo standards with a good, but concise usage guide inline. I did this same repo across several models/agents to compare the choices and code style of each. This one was Neon in the Antigravity-cli.
```
then
```
Make the total number of optimizer updates configurable for every training stage this repository already implements. I need to enter an arbitrary positive integer in the TUI and specify it through the CLI for pretraining, supervised post-training, and DPO wherever those stages exist.

One step means one completed optimizer update. If I request 37 steps, a successful run must perform exactly 37 updates, including when a dataset traversal ends before step 37 or the limit falls partway through an epoch. Preserve the existing defaults and CLI flags when I omit the override. Follow this repo's naming and UI conventions. Show the selected total before starting, validate the value, and make progress and the final checkpoint reflect the completed count.

Inspect each stage first. If both interfaces already satisfy this, verify them and leave the implementation alone. Limit edits to the step controls and their focused tests. Preserve model presets, architecture, objectives, tokenization, and data loading.

Verify an off-menu count, invalid input, and default behavior. Report the exact command, TUI keys, test results, and any failure for every supported stage. Leave changes uncommitted and unstaged.
```


## License

[MIT License with Attribution](LICENSE) - Copyright (c) 2026 Ardea AI Corp.
