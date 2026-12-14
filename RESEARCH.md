# Closed-Form Gradient-Delta Memory (GDM)

## 1. Core Insight

Autoregressive language models usually sit on one side of a sharp divide:

1. **Frozen-weight inference with self-supervised fast weights** (linear attention, Mamba-2, Gated DeltaNet, TTT-Linear): parallelizable during training and $O(1)$ memory at decode time, but every fast-weight update is driven by internal learned projections $(k_t, v_t)$ that never observe whether the model's own vocabulary-space prediction of $x_t$ actually succeeded or failed.
2. **True loss-driven test-time adaptation** (Dynamic Evaluation, TTT-E2E): updates weights from the realized next-token cross-entropy loss $\mathcal{L}_{t-1} = -\log p_{t-1}(x_t)$, but requires sequential backpropagation at test time (breaking KV caching and multiplying latency) and/or expensive second-order meta-gradients during training.

For a linear output head $z_{t-1} = W_{\text{out}} h_{t-1}$, the exact analytical gradient of the realized next-token cross-entropy loss with respect to the pre-logit hidden state requires **zero backpropagation**:

$$g_\tau = \nabla_{h_{\tau-1}} \mathcal{L}^{\text{base}}_{\tau-1} = W_{\text{out}}^\top \left(p^{\text{base}}_{\tau-1} - e_{x_\tau}\right) = \mathbb{E}_{y \sim p^{\text{base}}_{\tau-1}}[w_y] - w_{x_\tau} \in \mathbb{R}^d$$

where $w_y$ is row $y$ of `lm_head.weight` and $p^{\text{base}}_{\tau-1} = \text{softmax}(z^{\text{base}}_{\tau-1})$. Because $p^{\text{base}}_{\tau-1}$ depends only on $x_{<\tau}$ and $x_\tau$ is causally observed at step $\tau$, both the descent direction $-g_\tau$ and scalar surprisal $s_\tau = -\log p^{\text{base}}_{\tau-1}(x_\tau)$ are strictly causal and computable in parallel across all positions $\tau = 1 \dots T$.

Clark et al. (EMNLP 2022) exploited this identity to build additive **Fast Weight Layers (FWLs)**: $M_\tau^{\text{add}} = \gamma M_{\tau-1}^{\text{add}} + \beta k_\tau (-g_\tau)^\top$. However, parallelizing over sequence length forces $g_\tau$ to be evaluated **open-loop** from the unadapted base logits $p^{\text{base}}_{\tau-1}$, creating two structural failure modes:

- **Open-Loop Repetition Overshoot**: When a novel pattern $(k \mapsto y^*)$ repeats $N$ times within a document, the unadapted base model continues emitting a large $-g_\tau$ on every occurrence. Under additive accumulation ($\alpha \approx 1$), the retrieved correction scales linearly with repetition count ($M_N^{\text{add}\top} k \approx N \beta v^*$), forcing tiny learning rates or rapid forgetting to prevent logit explosion.
- **Non-Stationary Overwrite Failure**: If a document establishes $k \mapsto A$ and later revises it to $k \mapsto B$, additive accumulation superimposes the new gradient onto the accumulated stale gradient mass rather than erasing the old association.

**Proposed Mechanism (Closed-Form Gradient-Delta Memory, GDM).** Replace additive accumulation with Qwen4's **Gated Delta Rule** applied directly to the preconditioned analytical cross-entropy descent direction:

$$M_\tau = \alpha_\tau M_{\tau-1} + \beta_\tau k_\tau \left( v_\tau - \alpha_\tau M_{\tau-1}^\top k_\tau \right)^\top, \qquad o_t = M_t^\top q_t$$

- **Key**: $k_\tau = \text{L2Norm}(W_k \tilde{h}_{\tau-1})$, indexing the context state that made the prediction at $\tau - 1$.
- **Value**: $v_\tau = W_v\big((w_{x_\tau} - \mathbb{E}_{p^{\text{base}}_{\tau-1}}[w]) / w_{\text{rms}}\big)$, scaled by the global scalar RMS of $W_{\text{out}}$ so predictable tokens ($p^{\text{base}}_{\tau-1}(x_\tau) \to 1$) write **exact zero** and consume no memory capacity.
- **Surprisal-conditioned gates**: $\alpha_\tau \in (0, 1]$ and $\beta_\tau \in (0, 1)$ depend on $[\tilde{h}_{\tau-1}; \log(1 + s_\tau)]$, with $\beta_\tau = 0, \log\alpha_\tau = 0$ at step 0 (no cache) and on padded boundaries.
- **Query and residual readout**: $q_t = \text{L2Norm}(W_q \tilde{h}_t) / \sqrt{d_k}$, gated through `Qwen4RMSNormGated` and a zero-initialized `out_proj` so adapted hidden states $h_t^{\text{adapted}} = h_t + \Delta h_t$ start functionally identical to the unmodified baseline.
- **Exact closed-loop self-damping in parallel**: Even though $g_\tau$ is computed open-loop from `base_logits`, for a repeated unit-norm key $k$ with target $v^*$ and $\alpha \approx 1$, the delta subtraction yields $M_N^\top k = (1 - (1 - \beta)^N) v^* \to v^*$. A large write rate $\beta$ achieves strong one-shot adaptation without linear overshoot on repeated occurrences, and a single contradictory update $v^{**}$ overwrites $v^*$ instead of fighting $N$ stale copies.
- **Zero-backprop training and $O(1)$ cache**: Training runs 100% in parallel via Qwen4's existing `chunk_gated_delta_rule` UT-transform with detached `p_base` and `lm_head.weight` inside the gradient target (no second-order autograd), anchored by a lightweight base cross-entropy loss (`gdm_base_loss_weight = 0.25`) so `p_base` remains calibrated. Incremental decoding caches only `(recurrent_state, prev_hidden, prev_expected_w, prev_logsumexp, prev_valid)`, achieving $O(1)$ memory in both sequence length $T$ and vocabulary size $V$ (since $-\log p_{t-1}(x_t) = \text{logsumexp}(z_{t-1}) - h_{t-1} \cdot w_{x_t}$).

## 2. Why It Could Matter

Hybrid linear + sparse attention architectures (like Qwen4-35B-A3B) have solved sub-quadratic sequence mixing, yet inference still treats model parameters as static during a prompt or session. If analytical-gradient delta memory delivers genuine test-time adaptation at a fraction of the compute of backprop-based TTT (zero test-time autograd, zero second-order training graphs, $O(1)$ cache state, compatible with KV caching and QSA), it offers a drop-in architectural primitive for continuous in-context adaptation, counterfactual belief revision, and long-document specialization across any autoregressive LM.

## 3. Closest Prior Work & What Is New

| Prior Work | Primary Source | Relation to GDM | Key Limitation Addressed Here |
| :--- | :--- | :--- | :--- |
| **Fast Weight Layers** (Clark et al., EMNLP 2022) | [arXiv:2212.02475](https://arxiv.org/abs/2212.02475) | Closest prior work: meta-learns parallel linear-attention fast weights driven by exact output-layer CE gradients. | Uses additive accumulation with fixed decay; suffers open-loop repetition overshoot and cannot selectively overwrite stale bindings. |
| **Dynamic Evaluation** (Krause et al., ICML 2018) | [arXiv:1709.07432](https://arxiv.org/abs/1709.07432) | Adapts weights at test time via true next-token CE gradients. | Requires sequential full-model backprop (>3x latency), breaks KV caching, and is not meta-learned end-to-end. |
| **Continuous Neural Cache** (Grave et al., ICLR 2017) | [arXiv:1612.04426](https://arxiv.org/abs/1612.04426) | Stores past `(h_{t-1}, x_t)` pairs for test-time retrieval. | $O(T)$ growing cache, no prediction-error suppression of predictable tokens, no erasure on overwrite. |
| **Fast Weight Programmers / Gated DeltaNet** (Schlag et al., ICML 2021; Yang et al., ICLR 2025) | [arXiv:2102.11174](https://arxiv.org/abs/2102.11174), [arXiv:2412.06464](https://arxiv.org/abs/2412.06464) | Establishes delta-rule fast weights and chunkwise gated delta UT-transform. | Purely self-supervised internal projections $(k_t, v_t)$; never sees external vocabulary-space CE gradients or surprisal. |
| **TTT-Linear / TTT-E2E / In-Place TTT** (Sun et al., 2024; Tandon et al., 2025; Feng et al., 2026) | [arXiv:2407.04620](https://arxiv.org/abs/2407.04620), [arXiv:2512.23675](https://arxiv.org/abs/2512.23675), [arXiv:2604.06169](https://arxiv.org/abs/2604.06169) | Modern test-time training for long contexts. | TTT-Linear optimizes internal reconstruction; TTT-E2E uses sequential backprop and second-order meta-learning; In-Place TTT updates MLP down-projections in chunks rather than closed-form per-token CE-gradient delta memory. |

**Exact Novelty Claim.** To the best of our public literature check, no prior work (a) pairs the exact analytical output-head cross-entropy descent vector and scalar surprisal with the chunkwise Gated Delta Rule (`chunk_gated_delta_rule` / `recurrent_gated_delta_rule`) to resolve the open-loop overshoot and overwrite failures of parallel Fast Weight Layers (Clark et al., 2022) without backpropagation or second-order gradients, and (b) directly isolates both the CE-gradient signal (`gradient_delta` vs parameter-matched `token_delta`) and the delta-rule update (`gradient_delta` vs parameter-matched modernized Clark-2022 `gradient_additive`) inside a 3:1 GDN+QSA+MoE hybrid architecture.

**Candid Remaining Uncertainty.**
1. Literature searches cannot guarantee no concurrent or unpublished preprint combines Clark et al. (2022) with Gated DeltaNet.
2. Because Qwen4 already contains three Gated DeltaNet layers per macro-block, the backbone itself may already absorb much of the short-range repetition gain on small character-level windows (`seq_len = 256`), making any natural-text `val_ce` delta modest unless context length or domain shift is larger.
3. For large vocabularies ($V = 248\text{k}$), computing `p_base @ lm_head.weight` over the full vocabulary is expensive unless truncated via `gdm_top_k_expectation` (implemented and opt-in, though exact full softmax is used at `tiny` char-vocab scale). Furthermore, computing `lm_head` twice (`base_logits` and `adapted_logits`) adds real FLOPs/token; the experiment explicitly measures wall-clock-matched validation CE to test whether the adaptation gain outweighs the overhead.

## 4. Pre-Registered Predictions, Controls, and Falsification Criteria

> **Epistemic Status:** Everything in this section states **pre-registered predictions** made before execution. **Zero experiments, benchmarks, or tests have been run yet.**

### Experimental Arms & Confound Controls

All 4 arms train on the exact same corpus (`tinyshakespeare.txt` by default), exact same batch stream per seed, exact same optimizer schedule (`400` steps, `batch_size = 16`, `seq_len = 256`, `1,632,000` training tokens/run), and 3 paired random seeds (`42, 43, 44`). `Qwen4ForCausalLM` initializes the backbone and `lm_head` before constructing `self.gdm`, guaranteeing bit-for-bit identical initial backbone weights across all 4 arms on each seed, and bit-for-bit identical initial GDM weights across the 3 GDM arms.

| Arm | `gdm_mode` | Extra Params vs Baseline | Purpose |
| :--- | :--- | :--- | :--- |
| `baseline` | `"none"` | `0` | Unmodified Qwen4 (`tiny`, 4 layers: 3 GDN + 1 QSA + MoE + PLE) |
| `token_delta` (Control A) | `"token_delta"` | `+P` (exact match) | Same Gated Delta Head and `gdm_base_loss_weight = 0.25`, but writes raw realized unembedding `w_{x_t} / w_rms` with zero surprisal input. Rules out extra recurrent capacity or base-loss regularization as the explanation. |
| `gradient_additive` (Control B) | `"gradient_additive"` | `+P` (exact match) | Modernized Clark et al. (2022) FWL: identical projections, QK-L2norm, surprisal gates, and analytical CE gradient `(w_{x_t} - E_p[w]) / w_rms`, but additive update (`M_t = alpha_t M_{t-1} + beta_t k_t v_t^T`). Isolates the Gated Delta Rule from additive linear attention. |
| `gradient_delta` (Ours) | `"gradient_delta"` | `+P` (exact match) | Full mechanism: analytical CE gradient, surprisal-conditioned gates, and Gated Delta Rule. |

### Primary Metric & Predictions

- **Primary Metric**: Held-out natural validation cross-entropy `val_ce_train_len` (nats/token, averaged across 3 paired seeds at `seq_len = 256`), accompanied by wall-clock-matched validation CE (`val_ce_matched_time`) and 2x context-length extrapolation (`val_ce_extrap` at `seq_len = 512`).
- **Diagnostic Stress Probes (evaluated zero-shot on the trained natural-text checkpoints, with zero synthetic data in training)**:
  1. `natural_repeat_ce`: CE on naturally re-occurring 4-grams inside untouched 512-token held-out validation passages.
  2. `repetition_probe`: Counterfactual valid-vocab `trigger -> target` bindings embedded in held-out distractors repeated $N = 12$ times; measures `repetition_one_shot_ce`, `repetition_late_ce`, `repetition_overshoot`, and fast-weight state Frobenius norm growth ratio `repetition_state_norm_growth` ($\|M_{12}\|_F / \|M_1\|_F$).
  3. `overwrite_probe`: Establishes `trigger -> target_A` for 6 occurrences in held-out distractors, then flips mid-sequence to `trigger -> target_B` for 4 occurrences; measures `overwrite_recovery_ce` (post-flip CE on `target_B`) and `overwrite_stale_pref_rate` (fraction of post-flip tokens still ranking stale `A` above new `B`).

**Falsifiable Predictions:**
1. **P1 (Natural LM & Wall-Clock Efficiency)**: `gradient_delta` achieves lower `val_ce_train_len`, `val_ce_extrap`, and `natural_repeat_ce` than `baseline`, `token_delta`, and `gradient_additive` on 3/3 seeds, and remains below `baseline` on `val_ce_matched_time`.
2. **P2 (Open-Loop Overshoot Suppression)**: On `repetition_probe`, `gradient_delta` exhibits lower `repetition_state_norm_growth`, lower `repetition_overshoot`, and lower `repetition_late_ce` than `gradient_additive`.
3. **P3 (Mid-Context Belief Revision)**: On `overwrite_probe`, `gradient_delta` achieves lower `overwrite_recovery_ce` and lower `overwrite_stale_pref_rate` than both `gradient_additive` (which fights accumulated stale gradient mass) and `token_delta` (which pollutes memory with predictable distractors).

### Decision Matrix (What Supports, Weakens, or Rules Out the Hypothesis)

| Outcome Pattern | Interpretation | Next Research Action |
| :--- | :--- | :--- |
| **Supported**: `gradient_delta` beats `baseline`, `token_delta`, and `gradient_additive` on `val_ce_train_len` (3/3 seeds), shows lower `repetition_state_norm_growth` and `overwrite_recovery_ce` than `gradient_additive`, and holds advantage at `val_ce_matched_time`. | Both the analytical CE-gradient signal and delta-rule self-damping contribute causally beyond parameter count and compute. | Justifies scaling up (`--preset small --tokenizer tiktoken`, longer contexts, and `gdm_top_k_expectation` sweep). |
| **Weakened / Mechanism-Only**: `gradient_delta` clearly beats `gradient_additive` and `token_delta` on `repetition_probe` and `overwrite_probe` (confirming P2/P3), but ties `baseline` on `val_ce_train_len` or loses on `val_ce_matched_time`. | The self-damping overwrite mechanism works as predicted, but short stationary character windows do not reward the extra `lm_head` compute. | Evaluate on multi-document / domain-shift / BPE corpora or test cheaper `gdm_top_k_expectation` and mid-stack/single-projection formulations before investing further. |
| **Ruled Out (Gradient Signal Unnecessary)**: `token_delta` matches or beats `gradient_delta` on `val_ce_train_len`, `natural_repeat_ce`, and probes. | Gains come from extra recurrent head capacity or `gdm_base_loss_weight` regularization, not the analytical CE gradient. | Abandon CE-gradient conditioning; investigate plain top-level DeltaNet heads instead. |
| **Ruled Out (Delta Rule Unnecessary)**: `gradient_additive` matches or beats `gradient_delta` on `val_ce_train_len`, `repetition_late_ce`, and `overwrite_recovery_ce`. | Data-dependent decay `alpha_t` alone prevents overshoot and handles overwrites, making the delta subtraction redundant. | Retain simpler Clark-style gated additive FWL; discard delta-rule hypothesis for CE gradients. |
| **Ruled Out (No Gain Over Baseline)**: `baseline` beats or matches all three GDM arms across `val_ce_train_len`, `val_ce_extrap`, and probes. | Qwen4's existing 3:1 GDN+QSA stack already saturates test-time adaptation at this scale, or detached base-logit feedback interferes with training. | Do not scale up this formulation without revisiting how `base_logits` is supervised or coupling GDM earlier in the stack. |

### Observed Results

*Pending execution.* No training runs, probes, or tests were executed during implementation. Run the command below to populate `results/<YYYYMMDD_HHMMSS-gdm-study>/summary.md` and `measurements.json`.

## 5. Code Walkthrough

- [qwentorch/config.py](qwentorch/config.py): Adds `GDMMode`, opt-in GDM fields (`gdm_mode="none"` by default, head geometry properties, `gdm_base_loss_weight`, `gdm_chunk_size`, `gdm_top_k_expectation`), validation, and `PretrainConfig` opt-in plumbing. All default presets stay `"none"`.
- [qwentorch/model/gdm.py](qwentorch/model/gdm.py): Pure-PyTorch implementation of `GDMState`, `chunk_additive_linear_rule`, `recurrent_additive_linear_rule`, `compute_expected_unembedding`, and `GradientDeltaMemory` supporting `"gradient_delta"`, `"gradient_additive"`, and `"token_delta"` with exact parameter parity, multi-timescale `A_log`, zero-initialized `out_proj`, padding isolation, and $O(1)$ cache continuity.
- [qwentorch/model/cache.py](qwentorch/model/cache.py): Extends `Qwen4HybridCache` with optional `gdm_state` (`None` when GDM is disabled).
- [qwentorch/model/decoder.py](qwentorch/model/decoder.py): Integrates opt-in `self.gdm` into `Qwen4ForCausalLM`, initializes base weights strictly before constructing `self.gdm` (ensuring bit-for-bit matched initial backbone weights across arms), records `base_ce_loss` on `Qwen4CausalLMOutput`, and reports `"gdm"` in `parameter_breakdown()`.
- [qwentorch/engine/pretrain.py](qwentorch/engine/pretrain.py) and [qwentorch/cli.py](qwentorch/cli.py): Plumbs opt-in `--gdm-mode` and `--gdm-base-loss-weight` into `uv run train` while keeping defaults completely unchanged.
- [qwentorch/experiment.py](qwentorch/experiment.py) and [qwentorch/viz/plots.py](qwentorch/viz/plots.py): End-to-end 4-arm paired-seed experiment runner (`uv run experiment`), active FLOPs/token estimator, wall-clock-matched CE interpolation, natural/repetition/overwrite zero-shot probe suite, comparison PNG plots, and automated Markdown falsification summary.
- [pyproject.toml](pyproject.toml): Exposes `uv run experiment` (and `uv run poe experiment`).
- [tests/model/test_gdm.py](tests/model/test_gdm.py) and [tests/test_experiment.py](tests/test_experiment.py): Unrun unit and integration tests for additive/delta parity, analytical self-damping and overwrite behavior, vanishing zero-error writes, matched backbone init, causality, cache/segment parity, padding isolation, CLI defaults, probes, and experiment wiring.

## 6. Running the Controlled Experiment (M4 Max, 128 GB)

From the repository root, run this single command:

```bash
uv run experiment
```

What this command does automatically:
1. Ensures `./datasets/tinyshakespeare.txt` is present (downloading it once if missing) and builds a shared character tokenizer and 90/10 train/validation split.
2. Trains all 4 arms (`baseline`, `token_delta`, `gradient_additive`, `gradient_delta`) on the `tiny` preset across 3 paired seeds (`42, 43, 44`), 400 steps each (`batch_size=16`, `seq_len=256`, `device=auto` -> MPS on M4 Max).
3. Evaluates every checkpoint zero-shot on held-out natural text (`seq_len=256` and `seq_len=512`), natural 4-gram repeat recall, the 12-occurrence repetition/state-norm probe, and the mid-context belief-revision overwrite probe.
4. Writes all outputs under `results/<YYYYMMDD_HHMMSS-gdm-study>/`:
   - `settings.json` (full configs, corpus SHA-256, exact parameter counts, active FLOPs/token)
   - `measurements.json` (per-run metrics, seed means/stds, paired deltas, curves, verdict)
   - `summary.md` (readable comparison tables and falsification verdict)
   - `comparison_curves.png` (val CE vs step and vs wall-clock time)
   - `adaptation_probes.png` (repetition CE, fast-weight state norm `||M_t||_F`, and post-flip belief revision)
   - `models/` and `runs/` (per-arm checkpoints and individual step logs)

Optional follow-up commands if initial results warrant scaling up:

```bash
# Larger 8-layer BPE follow-up (if tiny study supports scaling)
uv run experiment --preset small --tokenizer tiktoken --steps 600 --batch-size 8 --seq-len 256 --slug gdm-small-bpe
```

## 7. Running Tests (Separate from the Experiment)

Run the new GDM and experiment wiring tests:

```bash
uv run pytest tests/model/test_gdm.py tests/test_experiment.py -v
```

Run the full repository test suite and static checks:

```bash
uv run poe devops
```
