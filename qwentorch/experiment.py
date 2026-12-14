"""Controlled multi-arm experiment harness for Closed-Form Gradient-Delta Memory (GDM).

Runs a paired-seed comparison of:
  1. `baseline`: unmodified Qwen4-35B-A3B hybrid topology (`gdm_mode="none"`).
  2. `token_delta`: parameter-matched DeltaNet head writing raw realized unembeddings
     (isolates extra head capacity/parameters from the cross-entropy gradient signal).
  3. `gradient_additive`: parameter-matched modernized Clark et al. (2022) Fast Weight
     Layer writing analytical CE gradients with additive accumulation (isolates the
     Gated Delta Rule from additive linear attention).
  4. `gradient_delta`: full Closed-Form Gradient-Delta Memory (analytical CE gradients,
     surprisal-conditioned gates, and Gated Delta Rule self-damping/overwrite).

Saves settings, raw per-seed measurements, paired deltas, diagnostic probe curves,
headless matplotlib comparison plots, and a readable Markdown verdict under
`results/<YYYYMMDD_HHMMSS-slug>/`.
"""

import argparse
import hashlib
import json
import math
import statistics
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from qwentorch.config import GDMMode, ModelPreset, PretrainConfig, Qwen4Config, TokenizerKind, parse_positive_steps
from qwentorch.data.pretrain import PretrainTokenSplits, load_corpus_text, sample_causal_batch
from qwentorch.data.tokenizer import Tokenizer, build_tokenizer
from qwentorch.engine.device import resolve_device
from qwentorch.engine.pretrain import load_checkpoint, run_pretrain
from qwentorch.model.cache import Qwen4HybridCache
from qwentorch.model.decoder import Qwen4ForCausalLM
from qwentorch.runs import DEFAULT_DATASETS_ROOT, DEFAULT_RESULTS_ROOT, make_run_id
from qwentorch.viz.plots import load_metrics_jsonl, render_experiment_comparison_plots

ArmName = Literal["baseline", "token_delta", "gradient_additive", "gradient_delta"]

DEFAULT_ARMS: tuple[ArmName, ...] = ("baseline", "token_delta", "gradient_additive", "gradient_delta")
ARM_TO_GDM_MODE: dict[ArmName, GDMMode] = {
    "baseline": "none",
    "token_delta": "token_delta",
    "gradient_additive": "gradient_additive",
    "gradient_delta": "gradient_delta",
}

_MODEL_PRESETS = ("tiny", "small", "micro")
_TOKENIZER_KINDS = ("char", "tiktoken")


@dataclass(frozen=True)
class ExperimentConfig:
    """Validated settings for a controlled multi-arm GDM experiment."""

    preset: ModelPreset = "tiny"
    tokenizer: TokenizerKind = "char"
    dataset_path: Path | None = None
    slug: str = "gdm-study"
    max_steps: int = 400
    batch_size: int = 16
    sequence_length: int = 256
    extrapolation_length: int | None = None
    learning_rate: float = 6e-4
    min_learning_rate: float = 6e-5
    weight_decay: float = 0.01
    warmup_steps: int = 40
    grad_clip_norm: float = 1.0
    eval_interval: int = 25
    gdm_base_loss_weight: float = 0.25
    seeds: tuple[int, ...] = (42, 43, 44)
    arms: tuple[ArmName, ...] = DEFAULT_ARMS
    eval_batches: int = 32
    extrapolation_batches: int = 16
    num_probe_episodes: int = 16
    device: str = "auto"

    def __post_init__(self) -> None:
        if isinstance(self.max_steps, bool) or self.max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {self.max_steps}.")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}.")
        if self.sequence_length < 16:
            raise ValueError(f"sequence_length must be >= 16, got {self.sequence_length}.")
        if self.extrapolation_length is not None and self.extrapolation_length < self.sequence_length:
            raise ValueError(f"extrapolation_length ({self.extrapolation_length}) must be >= sequence_length ({self.sequence_length}).")
        if self.learning_rate <= 0.0 or self.min_learning_rate <= 0.0:
            raise ValueError("Learning rates must be positive.")
        if self.min_learning_rate > self.learning_rate:
            raise ValueError(f"min_learning_rate ({self.min_learning_rate}) cannot exceed learning_rate ({self.learning_rate}).")
        if self.weight_decay < 0.0 or self.grad_clip_norm < 0.0 or self.warmup_steps < 0:
            raise ValueError("weight_decay, grad_clip_norm, and warmup_steps must be non-negative.")
        if self.eval_interval <= 0:
            raise ValueError(f"eval_interval must be positive, got {self.eval_interval}.")
        if self.gdm_base_loss_weight < 0.0:
            raise ValueError(f"gdm_base_loss_weight must be non-negative, got {self.gdm_base_loss_weight}.")
        if not self.seeds:
            raise ValueError("At least one random seed is required.")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"seeds must be unique, got {self.seeds}.")
        if not self.arms:
            raise ValueError("At least one experiment arm is required.")
        invalid_arms = [arm for arm in self.arms if arm not in ARM_TO_GDM_MODE]
        if invalid_arms:
            raise ValueError(f"Unsupported arms: {invalid_arms}.")
        if self.eval_batches <= 0 or self.extrapolation_batches <= 0 or self.num_probe_episodes <= 0:
            raise ValueError("eval_batches, extrapolation_batches, and num_probe_episodes must be positive.")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["dataset_path"] = str(self.dataset_path) if self.dataset_path is not None else None
        payload["seeds"] = list(self.seeds)
        payload["arms"] = list(self.arms)
        return payload


@dataclass(frozen=True)
class RepetitionProbeBatch:
    """Deterministic batch of natural-distractor episodes with repeated counterfactual bindings."""

    input_ids: Tensor
    occurrence_target_positions: tuple[tuple[int, ...], ...]
    occurrence_end_indices: tuple[int, ...]
    pattern_len: int


@dataclass(frozen=True)
class OverwriteProbeBatch:
    """Deterministic batch of episodes establishing `trigger -> A` then overwriting to `trigger -> B`."""

    input_ids: Tensor
    phase1_target_positions: tuple[tuple[int, ...], ...]
    phase2_target_positions: tuple[tuple[int, ...], ...]
    stale_target_a_ids: Tensor
    pattern_len: int


@dataclass(frozen=True)
class ExperimentResult:
    """Top-level artifacts returned by `run_experiment`."""

    experiment_id: str
    output_dir: Path
    settings_path: Path
    measurements_path: Path
    summary_path: Path
    plot_paths: tuple[Path, ...]
    measurements: dict[str, Any]


def estimate_active_flops_per_token(config: Qwen4Config, *, sequence_length: int) -> dict[str, int]:
    """Estimate per-token forward active FLOPs (2 * MACs) for backbone and opt-in GDM head."""
    d = config.hidden_size
    hc = config.hc_count
    hyper_d = config.hyper_hidden_size

    # Gated DeltaNet per layer
    k_dim = config.linear_num_key_heads * config.linear_key_head_dim
    v_dim = config.linear_num_value_heads * config.linear_value_head_dim
    conv_dim = 2 * k_dim + v_dim
    gdn_linear = 2 * (
        d * conv_dim
        + d * v_dim
        + 2 * d * config.linear_num_value_heads
        + v_dim * d
        + conv_dim * config.linear_conv_kernel_dim
        + 4 * config.linear_num_value_heads * config.linear_key_head_dim * config.linear_value_head_dim
    )

    # QSA per layer
    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_key_value_heads * config.head_dim
    idx_dim = (config.indexer_n_heads + config.indexer_kv_heads) * config.indexer_head_dim
    active_keys = min(sequence_length, config.indexer_budget + config.indexer_compress_ratio - 1)
    active_blocks = max(1, sequence_length // config.indexer_compress_ratio)
    qsa_layer = 2 * (
        d * (2 * q_dim + 2 * kv_dim)
        + q_dim * d
        + d * idx_dim
        + config.indexer_n_heads * active_blocks * config.indexer_head_dim
        + 2 * config.num_attention_heads * active_keys * config.head_dim
    )

    # Sparse MoE per layer (top-k active routed experts + shared expert + router)
    moe_layer = 2 * (d * config.num_experts + config.num_experts_per_tok * (3 * d * config.moe_intermediate_size) + 3 * d * config.shared_expert_intermediate_size + d)

    # Hyper-connection mixers (2 per layer + 1 final collapse)
    hc_mix_per = 2 * (2 * hyper_d * config.hc_lowrank + hyper_d * hc)
    hc_total = hc_mix_per * (2 * config.num_hidden_layers) + 2 * (2 * hyper_d * config.hc_lowrank)

    # PLE layers
    ple_per = 2 * (config.ple_embed_dim * hyper_d + config.ple_embed_dim * d + hyper_d * config.ple_conv_kernel_size)
    ple_total = ple_per * len(config.ple_layer_ids)

    lm_head_flops = 2 * d * config.vocab_size
    backbone_flops = config.num_linear_layers * gdn_linear + config.num_full_layers * qsa_layer + config.num_hidden_layers * moe_layer + hc_total + ple_total + lm_head_flops

    gdm_flops = 0
    if config.gdm_mode != "none":
        gdm_k_dim = config.effective_gdm_num_key_heads * config.effective_gdm_key_head_dim
        gdm_v_dim = config.effective_gdm_num_value_heads * config.effective_gdm_value_head_dim
        proj_flops = 2 * (d * gdm_k_dim * 2 + d * gdm_v_dim * 2 + (d + 1) * config.effective_gdm_num_value_heads * 2 + gdm_v_dim * d)
        # Delta modes compute M^T k + update + read (4x), additive computes update + read (3x).
        state_mult = 3 if config.gdm_mode == "gradient_additive" else 4
        state_flops = 2 * state_mult * config.effective_gdm_num_value_heads * config.effective_gdm_key_head_dim * config.effective_gdm_value_head_dim
        # Adapted logits require a second lm_head projection; gradient modes also compute expected unembedding.
        expectation_vocab = config.vocab_size if config.gdm_top_k_expectation is None else min(config.vocab_size, config.gdm_top_k_expectation)
        expectation_flops = 0 if config.gdm_mode == "token_delta" else 2 * d * expectation_vocab
        gdm_flops = proj_flops + state_flops + lm_head_flops + expectation_flops

    return {
        "backbone_flops_per_token": int(backbone_flops),
        "gdm_flops_per_token": int(gdm_flops),
        "total_flops_per_token": int(backbone_flops + gdm_flops),
    }


def interpolate_val_ce_at_time(records: Sequence[Mapping[str, Any]], target_elapsed_sec: float) -> float:
    """Linearly interpolate validation CE at `target_elapsed_sec` from step-level metrics."""
    points = [(float(row["elapsed_sec"]), float(row["val_ce_loss"])) for row in records if row.get("val_ce_loss") is not None and row.get("elapsed_sec") is not None]
    if not points:
        raise ValueError("Metrics records contain no validation CE measurements.")
    points.sort(key=lambda item: item[0])
    if target_elapsed_sec <= points[0][0]:
        return points[0][1]
    if target_elapsed_sec >= points[-1][0]:
        return points[-1][1]
    for idx in range(len(points) - 1):
        t0, y0 = points[idx]
        t1, y1 = points[idx + 1]
        if t0 <= target_elapsed_sec <= t1:
            span = max(t1 - t0, 1e-12)
            weight = (target_elapsed_sec - t0) / span
            return y0 + (y1 - y0) * weight
    return points[-1][1]


def _pick_pattern_slice(
    tokens: Tensor,
    *,
    start_hint: int,
    pattern_len: int,
    eos_token_id: int,
    forbidden_first: set[int] | None = None,
    forbidden_patterns: set[tuple[int, ...]] | None = None,
) -> tuple[int, tuple[int, ...]]:
    """Deterministically select a valid `pattern_len`-token slice from held-out `tokens`."""
    total = int(tokens.shape[0])
    max_start = max(1, total - pattern_len - 1)
    forbidden_first = forbidden_first or set()
    forbidden_patterns = forbidden_patterns or set()

    # First pass: avoid EOS and forbidden first tokens / patterns.
    for offset in range(max_start):
        pos = (start_hint + offset * 7) % max_start
        cand = tuple(int(x) for x in tokens[pos : pos + pattern_len].tolist())
        if eos_token_id in cand:
            continue
        if cand[0] in forbidden_first or cand in forbidden_patterns:
            continue
        return pos, cand

    # Fallback pass for tiny alphabets in synthetic unit tests: only avoid identical pattern.
    for offset in range(max_start):
        pos = (start_hint + offset) % max_start
        cand = tuple(int(x) for x in tokens[pos : pos + pattern_len].tolist())
        if cand not in forbidden_patterns:
            return pos, cand

    fallback = tuple(int(x) for x in tokens[:pattern_len].tolist())
    return 0, fallback


def _slice_distractor(tokens: Tensor, cursor: int, length: int) -> tuple[list[int], int]:
    """Slice a contiguous distractor span of `length` tokens, wrapping cleanly if needed."""
    total = int(tokens.shape[0])
    if length <= 0:
        return [], cursor
    result: list[int] = []
    pos = cursor % total
    remaining = length
    while remaining > 0:
        take = min(remaining, total - pos)
        result.extend(int(x) for x in tokens[pos : pos + take].tolist())
        pos = (pos + take) % total
        remaining -= take
    return result, pos


def build_repetition_probe_episodes(
    val_tokens: Tensor,
    *,
    episode_len: int,
    num_episodes: int,
    eos_token_id: int,
    seed: int = 20_000,
) -> RepetitionProbeBatch:
    """Build natural-distractor held-out episodes repeating a counterfactual binding `N` times."""
    if episode_len < 24:
        raise ValueError(f"episode_len must be >= 24, got {episode_len}.")
    if val_tokens.ndim != 1 or val_tokens.shape[0] < 16:
        raise ValueError(f"val_tokens must be a 1D tensor of length >= 16, got shape {tuple(val_tokens.shape)}.")

    val_cpu = val_tokens.detach().cpu().long()
    pattern_len = 3 if episode_len >= 64 else 2
    pair_len = pattern_len * 2
    num_occurrences = max(3, min(12, episode_len // (pair_len + 24)))
    while num_occurrences * (pair_len + 2) + 2 > episode_len and num_occurrences > 3:
        num_occurrences -= 1

    total_distractor = episode_len - num_occurrences * pair_len
    gap = total_distractor // (num_occurrences + 1)
    leading_gap = gap + (total_distractor - gap * (num_occurrences + 1))

    generator = torch.Generator(device="cpu").manual_seed(seed)
    total_val = int(val_cpu.shape[0])
    episodes: list[list[int]] = []
    occ_target_positions: list[tuple[int, ...]] = []
    occ_end_indices: list[int] = []

    for ep_idx in range(num_episodes):
        hint_trigger = int(torch.randint(0, max(1, total_val - pattern_len - 1), (1,), generator=generator).item())
        trig_pos, trigger = _pick_pattern_slice(val_cpu, start_hint=hint_trigger, pattern_len=pattern_len, eos_token_id=eos_token_id)
        natural_next = int(val_cpu[(trig_pos + pattern_len) % total_val].item())

        hint_target = (hint_trigger + max(17, total_val // 3) + ep_idx * 31) % max(1, total_val - pattern_len - 1)
        _, target = _pick_pattern_slice(
            val_cpu,
            start_hint=hint_target,
            pattern_len=pattern_len,
            eos_token_id=eos_token_id,
            forbidden_first={natural_next},
            forbidden_patterns={trigger},
        )

        cursor = (hint_trigger + max(29, total_val // 2) + ep_idx * 53) % total_val
        seq: list[int] = []
        lead_span, cursor = _slice_distractor(val_cpu, cursor, leading_gap)
        seq.extend(lead_span)

        ep_targets: list[tuple[int, ...]] = []
        ep_ends: list[int] = []
        for occ_idx in range(num_occurrences):
            pair_start = len(seq)
            seq.extend(trigger)
            seq.extend(target)
            target_start = pair_start + pattern_len
            ep_targets.append(tuple(range(target_start, target_start + pattern_len)))
            ep_ends.append(pair_start + pair_len)
            span, cursor = _slice_distractor(val_cpu, cursor, gap)
            seq.extend(span)

        assert len(seq) == episode_len
        episodes.append(seq)
        if ep_idx == 0:
            occ_target_positions = ep_targets
            occ_end_indices = ep_ends

    return RepetitionProbeBatch(
        input_ids=torch.tensor(episodes, dtype=torch.long),
        occurrence_target_positions=tuple(occ_target_positions),
        occurrence_end_indices=tuple(occ_end_indices),
        pattern_len=pattern_len,
    )


def build_overwrite_probe_episodes(
    val_tokens: Tensor,
    *,
    episode_len: int,
    num_episodes: int,
    eos_token_id: int,
    seed: int = 30_000,
) -> OverwriteProbeBatch:
    """Build episodes establishing `trigger -> target_A` then flipping mid-sequence to `trigger -> target_B`."""
    if episode_len < 24:
        raise ValueError(f"episode_len must be >= 24, got {episode_len}.")
    if val_tokens.ndim != 1 or val_tokens.shape[0] < 16:
        raise ValueError(f"val_tokens must be a 1D tensor of length >= 16, got shape {tuple(val_tokens.shape)}.")

    val_cpu = val_tokens.detach().cpu().long()
    pattern_len = 3 if episode_len >= 64 else 2
    pair_len = pattern_len * 2
    n_phase1 = max(2, min(6, episode_len // (pair_len + 34)))
    n_phase2 = max(2, min(4, n_phase1))
    total_occ = n_phase1 + n_phase2
    while total_occ * (pair_len + 1) + 2 > episode_len and n_phase1 > 2:
        n_phase1 -= 1
        n_phase2 = max(2, min(n_phase2, n_phase1))
        total_occ = n_phase1 + n_phase2

    total_distractor = episode_len - total_occ * pair_len
    gap = total_distractor // (total_occ + 1)
    leading_gap = gap + (total_distractor - gap * (total_occ + 1))

    generator = torch.Generator(device="cpu").manual_seed(seed)
    total_val = int(val_cpu.shape[0])
    episodes: list[list[int]] = []
    stale_a_rows: list[tuple[int, ...]] = []
    phase1_positions: list[tuple[int, ...]] = []
    phase2_positions: list[tuple[int, ...]] = []

    for ep_idx in range(num_episodes):
        hint_trigger = int(torch.randint(0, max(1, total_val - pattern_len - 1), (1,), generator=generator).item())
        trig_pos, trigger = _pick_pattern_slice(val_cpu, start_hint=hint_trigger, pattern_len=pattern_len, eos_token_id=eos_token_id)
        natural_next = int(val_cpu[(trig_pos + pattern_len) % total_val].item())

        hint_a = (hint_trigger + max(19, total_val // 4) + ep_idx * 37) % max(1, total_val - pattern_len - 1)
        _, target_a = _pick_pattern_slice(
            val_cpu,
            start_hint=hint_a,
            pattern_len=pattern_len,
            eos_token_id=eos_token_id,
            forbidden_first={natural_next},
            forbidden_patterns={trigger},
        )
        hint_b = (hint_a + max(23, total_val // 4) + ep_idx * 41) % max(1, total_val - pattern_len - 1)
        _, target_b = _pick_pattern_slice(
            val_cpu,
            start_hint=hint_b,
            pattern_len=pattern_len,
            eos_token_id=eos_token_id,
            forbidden_first={natural_next, target_a[0]},
            forbidden_patterns={trigger, target_a},
        )

        cursor = (hint_b + max(31, total_val // 3) + ep_idx * 59) % total_val
        seq: list[int] = []
        lead_span, cursor = _slice_distractor(val_cpu, cursor, leading_gap)
        seq.extend(lead_span)

        ep_p1: list[tuple[int, ...]] = []
        ep_p2: list[tuple[int, ...]] = []
        for _ in range(n_phase1):
            pair_start = len(seq)
            seq.extend(trigger)
            seq.extend(target_a)
            target_start = pair_start + pattern_len
            ep_p1.append(tuple(range(target_start, target_start + pattern_len)))
            span, cursor = _slice_distractor(val_cpu, cursor, gap)
            seq.extend(span)

        for _ in range(n_phase2):
            pair_start = len(seq)
            seq.extend(trigger)
            seq.extend(target_b)
            target_start = pair_start + pattern_len
            ep_p2.append(tuple(range(target_start, target_start + pattern_len)))
            span, cursor = _slice_distractor(val_cpu, cursor, gap)
            seq.extend(span)

        assert len(seq) == episode_len
        episodes.append(seq)
        stale_a_rows.append(target_a)
        if ep_idx == 0:
            phase1_positions = ep_p1
            phase2_positions = ep_p2

    return OverwriteProbeBatch(
        input_ids=torch.tensor(episodes, dtype=torch.long),
        phase1_target_positions=tuple(phase1_positions),
        phase2_target_positions=tuple(phase2_positions),
        stale_target_a_ids=torch.tensor(stale_a_rows, dtype=torch.long),
        pattern_len=pattern_len,
    )


@torch.no_grad()
def evaluate_natural_text_metrics(
    model: Qwen4ForCausalLM,
    val_tokens: Tensor,
    *,
    batch_size: int,
    sequence_length: int,
    eval_batches: int,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Evaluate held-out CE, early-vs-late adaptation, base-vs-adapted gain, and natural repeat recall."""
    was_training = model.training
    model.eval()
    eval_gen = torch.Generator(device="cpu").manual_seed(seed)

    total_ce = 0.0
    total_base_ce = 0.0
    early_ce_sum = 0.0
    late_ce_sum = 0.0
    repeat_ce_sum = 0.0
    repeat_count = 0
    novel_ce_sum = 0.0
    novel_count = 0
    quarter = max(1, (sequence_length - 1) // 4)
    start_time = time.perf_counter()

    try:
        for _ in range(eval_batches):
            input_ids, labels = sample_causal_batch(
                val_tokens,
                batch_size=batch_size,
                sequence_length=sequence_length,
                generator=eval_gen,
                device=device,
            )
            out = model(input_ids, labels=labels, deterministic_indexer=True)
            assert out.ce_loss is not None
            total_ce += float(out.ce_loss.item())
            base_val = out.base_ce_loss if out.base_ce_loss is not None else out.ce_loss
            total_base_ce += float(base_val.item())

            shift_logits = out.logits[:, :-1, :].float()
            shift_labels = labels[:, 1:]
            per_pos_ce = F.cross_entropy(
                shift_logits.reshape(-1, model.config.vocab_size),
                shift_labels.reshape(-1),
                reduction="none",
            ).reshape(batch_size, sequence_length - 1)

            early_ce_sum += float(per_pos_ce[:, :quarter].mean().item())
            late_ce_sum += float(per_pos_ce[:, -quarter:].mean().item())

            # Measure natural in-document 4-gram recall on untouched validation text.
            ids_cpu = input_ids.detach().cpu().tolist()
            ce_cpu = per_pos_ce.detach().cpu().tolist()
            for row_ids, row_ce in zip(ids_cpu, ce_cpu, strict=True):
                seen_4grams: set[tuple[int, int, int, int]] = set()
                for target_idx in range(3, sequence_length):
                    gram = (row_ids[target_idx - 3], row_ids[target_idx - 2], row_ids[target_idx - 1], row_ids[target_idx])
                    loss_val = float(row_ce[target_idx - 1])
                    if gram in seen_4grams:
                        repeat_ce_sum += loss_val
                        repeat_count += 1
                    else:
                        seen_4grams.add(gram)
                        novel_ce_sum += loss_val
                        novel_count += 1
    finally:
        model.train(was_training)

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    val_ce = total_ce / eval_batches
    val_base_ce = total_base_ce / eval_batches
    early_ce = early_ce_sum / eval_batches
    late_ce = late_ce_sum / eval_batches
    return {
        "val_ce": val_ce,
        "val_ppl": math.exp(min(val_ce, 20.0)),
        "val_base_ce": val_base_ce,
        "adaptation_gain": val_base_ce - val_ce,
        "early_ce": early_ce,
        "late_ce": late_ce,
        "late_minus_early_ce": late_ce - early_ce,
        "natural_repeat_ce": (repeat_ce_sum / repeat_count) if repeat_count > 0 else None,
        "natural_novel_ce": (novel_ce_sum / novel_count) if novel_count > 0 else None,
        "natural_repeat_count": repeat_count,
        "eval_ms_per_batch": elapsed_ms / eval_batches,
    }


@torch.no_grad()
def evaluate_repetition_probe(
    model: Qwen4ForCausalLM,
    probe: RepetitionProbeBatch,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate per-occurrence target CE and fast-weight state norm growth across repetitions."""
    was_training = model.training
    model.eval()
    input_ids = probe.input_ids.to(device=device)
    batch_size, seq_len = input_ids.shape

    cache = Qwen4HybridCache()
    logit_segments: list[Tensor] = []
    state_norms: list[float] = []
    prev_end = 0

    try:
        for occ_end in probe.occurrence_end_indices:
            seg = input_ids[:, prev_end:occ_end]
            out = model(seg, cache=cache, use_cache=True, deterministic_indexer=True)
            logit_segments.append(out.logits)
            gdm_state = cache.get_gdm()
            if gdm_state is not None:
                norm_val = float(gdm_state.recurrent_state.float().norm(dim=(-2, -1)).mean().item())
                state_norms.append(norm_val)
            prev_end = occ_end

        if prev_end < seq_len:
            tail_out = model(input_ids[:, prev_end:], cache=cache, use_cache=True, deterministic_indexer=True)
            logit_segments.append(tail_out.logits)
    finally:
        model.train(was_training)

    full_logits = torch.cat(logit_segments, dim=1)
    shift_logits = full_logits[:, :-1, :].float()
    shift_targets = input_ids[:, 1:]
    per_pos_ce = F.cross_entropy(
        shift_logits.reshape(-1, model.config.vocab_size),
        shift_targets.reshape(-1),
        reduction="none",
    ).reshape(batch_size, seq_len - 1)

    ce_by_occ: list[float] = []
    for target_positions in probe.occurrence_target_positions:
        logit_indices = [pos - 1 for pos in target_positions]
        occ_ce = float(per_pos_ce[:, logit_indices].mean().item())
        ce_by_occ.append(occ_ce)

    num_occ = len(ce_by_occ)
    late_count = max(1, num_occ // 3)
    early_min = min(ce_by_occ[: max(2, num_occ // 2)])
    state_norm_growth: float | None = None
    if state_norms:
        state_norm_growth = state_norms[-1] / max(state_norms[0], 1e-8)

    return {
        "ce_by_occurrence": ce_by_occ,
        "first_occ_ce": ce_by_occ[0],
        "one_shot_ce": ce_by_occ[1] if num_occ > 1 else ce_by_occ[0],
        "late_occ_ce": sum(ce_by_occ[-late_count:]) / late_count,
        "overshoot": ce_by_occ[-1] - early_min,
        "state_norm_by_occurrence": state_norms if state_norms else None,
        "state_norm_growth_ratio": state_norm_growth,
    }


@torch.no_grad()
def evaluate_overwrite_probe(
    model: Qwen4ForCausalLM,
    probe: OverwriteProbeBatch,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate mid-context belief revision (post-flip CE on new target B and stale A preference)."""
    was_training = model.training
    model.eval()
    input_ids = probe.input_ids.to(device=device)
    stale_a = probe.stale_target_a_ids.to(device=device)
    batch_size, seq_len = input_ids.shape

    try:
        out = model(input_ids, deterministic_indexer=True)
    finally:
        model.train(was_training)

    shift_logits = out.logits[:, :-1, :].float()
    shift_targets = input_ids[:, 1:]
    per_pos_ce = F.cross_entropy(
        shift_logits.reshape(-1, model.config.vocab_size),
        shift_targets.reshape(-1),
        reduction="none",
    ).reshape(batch_size, seq_len - 1)

    phase1_ces = [float(per_pos_ce[:, [pos - 1 for pos in positions]].mean().item()) for positions in probe.phase1_target_positions]
    phase2_ces = [float(per_pos_ce[:, [pos - 1 for pos in positions]].mean().item()) for positions in probe.phase2_target_positions]

    # Measure how often the model still ranks stale target A above new target B after observing B.
    stale_wins = 0
    stale_total = 0
    post_flip_slices = probe.phase2_target_positions[1:] if len(probe.phase2_target_positions) > 1 else probe.phase2_target_positions
    batch_idx = torch.arange(batch_size, device=device)
    for positions in post_flip_slices:
        for offset, target_pos in enumerate(positions):
            row_logits = shift_logits[:, target_pos - 1, :]
            new_b_ids = input_ids[:, target_pos]
            old_a_ids = stale_a[:, offset]
            logit_b = row_logits[batch_idx, new_b_ids]
            logit_a = row_logits[batch_idx, old_a_ids]
            stale_wins += int((logit_a > logit_b).sum().item())
            stale_total += batch_size

    recovery_ces = phase2_ces[1:] if len(phase2_ces) > 1 else phase2_ces
    return {
        "phase1_ce_by_occ": phase1_ces,
        "phase1_final_ce": phase1_ces[-1],
        "flip_shock_ce": phase2_ces[0],
        "post_flip_ce_by_occ": phase2_ces,
        "post_flip_recovery_ce": sum(recovery_ces) / len(recovery_ces),
        "post_flip_stale_pref_rate": stale_wins / max(1, stale_total),
    }


def _mean_std(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    mean_val = statistics.fmean(values)
    std_val = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": mean_val, "std": std_val}


def _aggregate_curves(per_seed_curves: Sequence[Sequence[float]]) -> list[float]:
    if not per_seed_curves:
        return []
    length = min(len(curve) for curve in per_seed_curves)
    return [statistics.fmean(curve[idx] for curve in per_seed_curves) for idx in range(length)]


def build_falsification_verdict(
    aggregate: Mapping[str, Mapping[str, Any]],
    paired_deltas: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate pre-registered falsification criteria from aggregated multi-arm results."""
    checks: dict[str, dict[str, Any]] = {}

    def _check_lower(key: str, pair_name: str, metric: str, description: str) -> None:
        pair = paired_deltas.get(pair_name, {})
        entry = pair.get(metric)
        if not entry:
            checks[key] = {"status": "NOT_RUN", "description": description, "delta_mean": None, "wins": None, "total_seeds": 0}
            return
        mean_delta = float(entry["mean"])
        wins = int(entry["improved_seeds"])
        total = int(entry["total_seeds"])
        if mean_delta < 0.0 and wins == total:
            status = "SUPPORTED"
        elif mean_delta < 0.0 and wins > total / 2:
            status = "PARTIAL"
        else:
            status = "NOT_SUPPORTED"
        checks[key] = {
            "status": status,
            "description": description,
            "delta_mean": mean_delta,
            "delta_std": float(entry["std"]),
            "wins": wins,
            "total_seeds": total,
        }

    _check_lower(
        "primary_vs_baseline",
        "gradient_delta_minus_baseline",
        "val_ce_train_len",
        "Primary metric: Gradient-Delta Memory lowers held-out natural val CE vs unmodified Qwen4 baseline.",
    )
    _check_lower(
        "gradient_signal_vs_token_delta",
        "gradient_delta_minus_token_delta",
        "val_ce_train_len",
        "Control A: Analytical CE gradient beats parameter-matched raw unembedding memory (`token_delta`).",
    )
    _check_lower(
        "delta_rule_vs_additive_val_ce",
        "gradient_delta_minus_gradient_additive",
        "val_ce_train_len",
        "Control B (natural text): Gated Delta Rule beats parameter-matched additive FWL (`gradient_additive`).",
    )
    _check_lower(
        "delta_rule_vs_additive_repetition",
        "gradient_delta_minus_gradient_additive",
        "repetition_late_ce",
        "Prediction 2 (repetition stability): Gated Delta Rule achieves lower late-repetition CE than additive FWL.",
    )
    _check_lower(
        "delta_rule_vs_additive_overwrite",
        "gradient_delta_minus_gradient_additive",
        "overwrite_recovery_ce",
        "Prediction 3 (belief revision): Gated Delta Rule recovers faster after mid-context overwrite than additive FWL.",
    )
    _check_lower(
        "wall_clock_efficiency_vs_baseline",
        "gradient_delta_minus_baseline",
        "val_ce_matched_time",
        "Compute fairness: Gradient-Delta Memory retains lower val CE at matched wall-clock training time.",
    )

    # Check state-norm damping directly (lower growth ratio = stronger self-damping).
    _check_lower(
        "state_norm_damping_vs_additive",
        "gradient_delta_minus_gradient_additive",
        "repetition_state_norm_growth",
        "Mechanism check: Gradient-Delta state norm ||M_t||_F grows less across repetitions than additive FWL.",
    )

    core_keys = ("primary_vs_baseline", "gradient_signal_vs_token_delta", "delta_rule_vs_additive_overwrite")
    core_statuses = [checks[k]["status"] for k in core_keys]
    if all(s == "SUPPORTED" for s in core_statuses):
        overall = "SUPPORTED"
    elif any(s in ("SUPPORTED", "PARTIAL") for s in core_statuses):
        overall = "MIXED_OR_PARTIAL"
    elif all(s == "NOT_RUN" for s in core_statuses):
        overall = "INCOMPLETE"
    else:
        overall = "REFUTED_AT_THIS_SCALE"

    return {
        "overall": overall,
        "arms_present": sorted(aggregate.keys()),
        "checks": checks,
    }


def render_experiment_summary_markdown(
    settings: Mapping[str, Any],
    measurements: Mapping[str, Any],
) -> str:
    """Format a concise, readable Markdown summary of settings, metrics, paired deltas, and verdict."""
    arms: list[str] = list(measurements["arms"])
    agg: Mapping[str, Mapping[str, Any]] = measurements["aggregate"]
    paired: Mapping[str, Mapping[str, Any]] = measurements["paired_deltas"]
    verdict: Mapping[str, Any] = measurements["verdict"]

    def _fmt_ms(arm: str, metric: str, digits: int = 4) -> str:
        val = agg.get(arm, {}).get(metric)
        if not isinstance(val, Mapping):
            return "n/a"
        return f"{float(val['mean']):.{digits}f} +/- {float(val['std']):.{digits}f}"

    lines = [
        f"# Experiment Summary: {settings['experiment_id']}",
        "",
        "## Settings",
        "",
        f"- Preset: `{settings['config']['preset']}` | Tokenizer: `{settings['config']['tokenizer']}` (vocab `{settings['vocab_size']}`)",
        f"- Dataset: `{settings['dataset_path']}` (sha256 `{settings['dataset_sha256'][:12]}`, train tokens `{settings['train_tokens']}`, val tokens `{settings['val_tokens']}`)",
        (
            f"- Training budget: `{settings['config']['max_steps']}` steps, batch size `{settings['config']['batch_size']}`, "
            f"seq len `{settings['config']['sequence_length']}` (`{settings['tokens_per_run']:,}` tokens/run)"
        ),
        f"- Extrapolation & probe length: `{settings['effective_extrapolation_length']}` tokens",
        f"- Seeds: `{settings['config']['seeds']}` | Device: `{settings['device']}`",
        "",
        "## Arm Comparison (Mean +/- Std Across Seeds)",
        "",
        "| Arm | Total Params | GDM Params | Active FLOPs/tok | Train Time (s) | Val CE (Train Len) | Val CE (Matched Time) | Val CE (Extrap) | Natural Repeat CE |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for arm in arms:
        info = agg[arm]
        lines.append(
            f"| `{arm}` | {info['total_params']:,} | {info['gdm_params']:,} | {info['active_flops_per_token']:,} "
            f"| {_fmt_ms(arm, 'train_elapsed_sec', 1)} | {_fmt_ms(arm, 'val_ce_train_len', 4)} "
            f"| {_fmt_ms(arm, 'val_ce_matched_time', 4)} | {_fmt_ms(arm, 'val_ce_extrap', 4)} "
            f"| {_fmt_ms(arm, 'natural_repeat_ce', 4)} |"
        )

    lines.extend(
        [
            "",
            "## Zero-Shot Adaptation & Diagnostic Probes",
            "",
            (
                "| Arm | Adaptation Gain (Base - Adapted) | Late - Early CE (Extrap) | Rep 1-Shot CE | Rep Late CE "
                "| Rep Overshoot | State Norm Growth | Overwrite Recovery CE | Stale Pref Rate |"
            ),
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for arm in arms:
        lines.append(
            f"| `{arm}` | {_fmt_ms(arm, 'adaptation_gain_train_len', 4)} | {_fmt_ms(arm, 'late_minus_early_ce_extrap', 4)} "
            f"| {_fmt_ms(arm, 'repetition_one_shot_ce', 4)} | {_fmt_ms(arm, 'repetition_late_ce', 4)} "
            f"| {_fmt_ms(arm, 'repetition_overshoot', 4)} | {_fmt_ms(arm, 'repetition_state_norm_growth', 3)} "
            f"| {_fmt_ms(arm, 'overwrite_recovery_ce', 4)} | {_fmt_ms(arm, 'overwrite_stale_pref_rate', 3)} |"
        )

    if paired:
        lines.extend(
            [
                "",
                "## Paired Per-Seed Deltas (Negative Means Lower / Better for First Arm)",
                "",
                "| Contrast | Val CE (Train Len) | Val CE (Matched Time) | Val CE (Extrap) | Rep Late CE | Overwrite Recovery CE | State Norm Growth |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for contrast_name, metrics_map in paired.items():

            def _fmt_delta(metric: str, digits: int = 4) -> str:
                entry = metrics_map.get(metric)
                if not entry:
                    return "n/a"
                return f"{entry['mean']:+.{digits}f} ({entry['improved_seeds']}/{entry['total_seeds']})"

            lines.append(
                f"| `{contrast_name}` | {_fmt_delta('val_ce_train_len')} | {_fmt_delta('val_ce_matched_time')} "
                f"| {_fmt_delta('val_ce_extrap')} | {_fmt_delta('repetition_late_ce')} "
                f"| {_fmt_delta('overwrite_recovery_ce')} | {_fmt_delta('repetition_state_norm_growth', 3)} |"
            )

    lines.extend(
        [
            "",
            f"## Falsification Verdict: `{verdict['overall']}`",
            "",
        ]
    )
    for check_name, check in verdict["checks"].items():
        delta_str = "n/a" if check["delta_mean"] is None else f"{check['delta_mean']:+.4f} ({check['wins']}/{check['total_seeds']} seeds)"
        lines.append(f"- **{check['status']}** (`{check_name}`, delta={delta_str}): {check['description']}")

    lines.append("")
    return "\n".join(lines)


def _compute_paired_deltas(
    per_run: Sequence[Mapping[str, Any]],
    *,
    first_arm: str,
    second_arm: str,
    metrics: Sequence[str],
) -> dict[str, dict[str, Any]]:
    by_arm_seed: dict[tuple[str, int], Mapping[str, Any]] = {(str(row["arm"]), int(row["seed"])): row for row in per_run}
    seeds = sorted({int(row["seed"]) for row in per_run})
    deltas: dict[str, dict[str, Any]] = {}

    for metric in metrics:
        diffs: list[float] = []
        for seed in seeds:
            row_a = by_arm_seed.get((first_arm, seed))
            row_b = by_arm_seed.get((second_arm, seed))
            if row_a is None or row_b is None:
                continue
            val_a = row_a.get(metric)
            val_b = row_b.get(metric)
            if val_a is None or val_b is None:
                continue
            diffs.append(float(val_a) - float(val_b))
        if not diffs:
            continue
        stats = _mean_std(diffs)
        assert stats is not None
        deltas[metric] = {
            "mean": stats["mean"],
            "std": stats["std"],
            "per_seed": diffs,
            "improved_seeds": sum(1 for d in diffs if d < 0.0),
            "total_seeds": len(diffs),
        }
    return deltas


def _aggregate_learning_curves(
    arm_records: Mapping[str, list[list[dict[str, Any]]]],
) -> dict[str, dict[str, list[float] | list[int]]]:
    curves: dict[str, dict[str, list[float] | list[int]]] = {}
    for arm, seed_runs in arm_records.items():
        if not seed_runs:
            continue
        eval_points_per_seed: list[list[tuple[int, float, float]]] = []
        for rows in seed_runs:
            pts = [(int(row["step"]), float(row["val_ce_loss"]), float(row["elapsed_sec"])) for row in rows if row.get("val_ce_loss") is not None]
            if pts:
                eval_points_per_seed.append(pts)
        if not eval_points_per_seed:
            continue

        min_len = min(len(pts) for pts in eval_points_per_seed)
        steps = [eval_points_per_seed[0][idx][0] for idx in range(min_len)]
        mean_val_ce: list[float] = []
        std_val_ce: list[float] = []
        mean_elapsed: list[float] = []
        for idx in range(min_len):
            ces = [pts[idx][1] for pts in eval_points_per_seed]
            times = [pts[idx][2] for pts in eval_points_per_seed]
            ce_stats = _mean_std(ces)
            assert ce_stats is not None
            mean_val_ce.append(ce_stats["mean"])
            std_val_ce.append(ce_stats["std"])
            mean_elapsed.append(statistics.fmean(times))
        curves[arm] = {
            "steps": steps,
            "mean_val_ce": mean_val_ce,
            "std_val_ce": std_val_ce,
            "mean_elapsed_sec": mean_elapsed,
        }
    return curves


def run_experiment(
    config: ExperimentConfig,
    *,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    datasets_root: Path = DEFAULT_DATASETS_ROOT,
) -> ExperimentResult:
    """Prepare inputs, run all arms across paired seeds, evaluate probes, and save artifacts."""
    device = resolve_device(config.device)
    dataset_path, corpus_text = load_corpus_text(config.dataset_path, datasets_root=datasets_root)
    dataset_sha256 = hashlib.sha256(corpus_text.encode("utf-8")).hexdigest()
    tokenizer: Tokenizer = build_tokenizer(config.tokenizer, corpus_text=corpus_text)

    base_model_config = replace(
        Qwen4Config.from_preset(config.preset, vocab_size=tokenizer.vocab_size),
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if config.sequence_length > base_model_config.max_position_embeddings:
        raise ValueError(f"sequence_length ({config.sequence_length}) exceeds preset max_position_embeddings ({base_model_config.max_position_embeddings}).")

    splits = PretrainTokenSplits.from_text(
        corpus_text,
        tokenizer,
        min_sequence_length=config.sequence_length,
    )

    requested_extrap = config.extrapolation_length if config.extrapolation_length is not None else min(config.sequence_length * 2, base_model_config.max_position_embeddings)
    if requested_extrap > base_model_config.max_position_embeddings:
        raise ValueError(f"extrapolation_length ({requested_extrap}) exceeds preset max_position_embeddings ({base_model_config.max_position_embeddings}).")
    effective_extrap_len = max(config.sequence_length, min(requested_extrap, int(splits.val_tokens.shape[0])))
    probe_episode_len = min(max(effective_extrap_len, 24), base_model_config.max_position_embeddings)

    experiment_id = make_run_id(config.slug)
    output_dir = results_root / experiment_id
    output_dir.mkdir(parents=True, exist_ok=True)
    arm_models_root = output_dir / "models"
    arm_runs_root = output_dir / "runs"

    rep_probe = build_repetition_probe_episodes(
        splits.val_tokens,
        episode_len=probe_episode_len,
        num_episodes=config.num_probe_episodes,
        eos_token_id=tokenizer.eos_token_id,
    )
    over_probe = build_overwrite_probe_episodes(
        splits.val_tokens,
        episode_len=probe_episode_len,
        num_episodes=config.num_probe_episodes,
        eos_token_id=tokenizer.eos_token_id,
    )

    arm_model_configs: dict[str, Qwen4Config] = {}
    arm_flops: dict[str, dict[str, int]] = {}
    for arm in config.arms:
        gdm_mode = ARM_TO_GDM_MODE[arm]
        arm_cfg = replace(base_model_config, gdm_mode=gdm_mode, gdm_base_loss_weight=config.gdm_base_loss_weight)
        arm_model_configs[arm] = arm_cfg
        arm_flops[arm] = estimate_active_flops_per_token(arm_cfg, sequence_length=config.sequence_length)

    settings: dict[str, Any] = {
        "experiment_id": experiment_id,
        "config": config.to_dict(),
        "device": str(device),
        "dataset_path": str(dataset_path),
        "dataset_sha256": dataset_sha256,
        "vocab_size": tokenizer.vocab_size,
        "train_tokens": int(splits.train_tokens.shape[0]),
        "val_tokens": int(splits.val_tokens.shape[0]),
        "tokens_per_run": config.max_steps * config.batch_size * (config.sequence_length - 1),
        "effective_extrapolation_length": effective_extrap_len,
        "arm_model_configs": {arm: cfg.to_dict() for arm, cfg in arm_model_configs.items()},
        "arm_flops": arm_flops,
    }
    settings_path = output_dir / "settings.json"
    settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    per_run_records: list[dict[str, Any]] = []
    arm_step_logs: dict[str, list[list[dict[str, Any]]]] = {arm: [] for arm in config.arms}
    per_seed_run_logs: dict[tuple[str, int], list[dict[str, Any]]] = {}

    total_runs = len(config.seeds) * len(config.arms)
    run_counter = 0

    for seed in config.seeds:
        for arm in config.arms:
            run_counter += 1
            arm_cfg = arm_model_configs[arm]
            print(
                f"[{run_counter}/{total_runs}] Training arm={arm} (gdm_mode={arm_cfg.gdm_mode}) | seed={seed} | steps={config.max_steps}",
                flush=True,
            )
            pretrain_cfg = PretrainConfig(
                preset=config.preset,
                tokenizer=config.tokenizer,
                dataset_path=dataset_path,
                slug=f"{arm.replace('_', '-')}-s{seed}",
                max_steps=config.max_steps,
                batch_size=config.batch_size,
                sequence_length=config.sequence_length,
                learning_rate=config.learning_rate,
                min_learning_rate=config.min_learning_rate,
                weight_decay=config.weight_decay,
                warmup_steps=config.warmup_steps,
                grad_clip_norm=config.grad_clip_norm,
                eval_interval=config.eval_interval,
                save_interval=config.max_steps,
                seed=seed,
                device=str(device),
                gdm_mode=arm_cfg.gdm_mode,
                gdm_base_loss_weight=config.gdm_base_loss_weight,
            )
            train_result = run_pretrain(
                pretrain_cfg,
                model_config=arm_cfg,
                models_root=arm_models_root,
                results_root=arm_runs_root,
                datasets_root=datasets_root,
                eval_batches=min(8, config.eval_batches),
            )
            step_rows = load_metrics_jsonl(train_result.run_paths.metrics_path)
            arm_step_logs[arm].append(step_rows)
            per_seed_run_logs[(arm, seed)] = step_rows

            model, _, _, _ = load_checkpoint(train_result.run_paths, device=device)
            breakdown = model.parameter_breakdown()
            train_elapsed = float(step_rows[-1]["elapsed_sec"])
            mean_tok_s = statistics.fmean(float(r["tokens_per_sec"]) for r in step_rows)

            nat_train_len = evaluate_natural_text_metrics(
                model,
                splits.val_tokens,
                batch_size=config.batch_size,
                sequence_length=config.sequence_length,
                eval_batches=config.eval_batches,
                device=device,
                seed=100_000 + seed,
            )
            nat_extrap = evaluate_natural_text_metrics(
                model,
                splits.val_tokens,
                batch_size=max(1, config.batch_size // 2),
                sequence_length=effective_extrap_len,
                eval_batches=config.extrapolation_batches,
                device=device,
                seed=200_000 + seed,
            )
            rep_metrics = evaluate_repetition_probe(model, rep_probe, device=device)
            over_metrics = evaluate_overwrite_probe(model, over_probe, device=device)

            run_row: dict[str, Any] = {
                "arm": arm,
                "gdm_mode": arm_cfg.gdm_mode,
                "seed": seed,
                "run_id": train_result.run_paths.run_id,
                "total_params": breakdown["total"],
                "gdm_params": breakdown["gdm"],
                "active_flops_per_token": arm_flops[arm]["total_flops_per_token"],
                "train_elapsed_sec": train_elapsed,
                "mean_tokens_per_sec": mean_tok_s,
                "final_train_ce": train_result.final_ce_loss,
                "val_ce_train_len": nat_train_len["val_ce"],
                "val_ppl_train_len": nat_train_len["val_ppl"],
                "val_base_ce_train_len": nat_train_len["val_base_ce"],
                "adaptation_gain_train_len": nat_train_len["adaptation_gain"],
                "eval_ms_per_batch": nat_train_len["eval_ms_per_batch"],
                "val_ce_extrap": nat_extrap["val_ce"],
                "val_base_ce_extrap": nat_extrap["val_base_ce"],
                "adaptation_gain_extrap": nat_extrap["adaptation_gain"],
                "late_minus_early_ce_extrap": nat_extrap["late_minus_early_ce"],
                "natural_repeat_ce": nat_extrap["natural_repeat_ce"],
                "natural_novel_ce": nat_extrap["natural_novel_ce"],
                "natural_repeat_count": nat_extrap["natural_repeat_count"],
                "repetition_first_ce": rep_metrics["first_occ_ce"],
                "repetition_one_shot_ce": rep_metrics["one_shot_ce"],
                "repetition_late_ce": rep_metrics["late_occ_ce"],
                "repetition_overshoot": rep_metrics["overshoot"],
                "repetition_ce_curve": rep_metrics["ce_by_occurrence"],
                "repetition_state_norm_curve": rep_metrics["state_norm_by_occurrence"],
                "repetition_state_norm_growth": rep_metrics["state_norm_growth_ratio"],
                "overwrite_phase1_final_ce": over_metrics["phase1_final_ce"],
                "overwrite_flip_shock_ce": over_metrics["flip_shock_ce"],
                "overwrite_recovery_ce": over_metrics["post_flip_recovery_ce"],
                "overwrite_stale_pref_rate": over_metrics["post_flip_stale_pref_rate"],
                "overwrite_post_flip_curve": over_metrics["post_flip_ce_by_occ"],
            }
            per_run_records.append(run_row)
            print(
                f"  -> val_ce={run_row['val_ce_train_len']:.4f} | extrap_ce={run_row['val_ce_extrap']:.4f} "
                f"| rep_late={run_row['repetition_late_ce']:.4f} | overwrite_rec={run_row['overwrite_recovery_ce']:.4f} "
                f"| time={train_elapsed:.1f}s",
                flush=True,
            )

    # Compute wall-clock-matched validation CE at each seed's fastest-arm completion time.
    for seed in config.seeds:
        seed_rows = [row for row in per_run_records if row["seed"] == seed]
        common_time = min(float(row["train_elapsed_sec"]) for row in seed_rows)
        for row in seed_rows:
            step_rows = per_seed_run_logs[(str(row["arm"]), seed)]
            row["matched_wall_clock_sec"] = common_time
            row["val_ce_matched_time"] = interpolate_val_ce_at_time(step_rows, common_time)

    # Aggregate across seeds per arm.
    scalar_metrics = (
        "train_elapsed_sec",
        "mean_tokens_per_sec",
        "eval_ms_per_batch",
        "final_train_ce",
        "val_ce_train_len",
        "val_ce_matched_time",
        "val_base_ce_train_len",
        "adaptation_gain_train_len",
        "val_ce_extrap",
        "adaptation_gain_extrap",
        "late_minus_early_ce_extrap",
        "natural_repeat_ce",
        "natural_novel_ce",
        "repetition_first_ce",
        "repetition_one_shot_ce",
        "repetition_late_ce",
        "repetition_overshoot",
        "repetition_state_norm_growth",
        "overwrite_phase1_final_ce",
        "overwrite_flip_shock_ce",
        "overwrite_recovery_ce",
        "overwrite_stale_pref_rate",
    )

    aggregate: dict[str, dict[str, Any]] = {}
    for arm in config.arms:
        rows = [row for row in per_run_records if row["arm"] == arm]
        arm_summary: dict[str, Any] = {
            "total_params": rows[0]["total_params"],
            "gdm_params": rows[0]["gdm_params"],
            "active_flops_per_token": rows[0]["active_flops_per_token"],
        }
        for metric in scalar_metrics:
            vals = [float(row[metric]) for row in rows if row.get(metric) is not None]
            arm_summary[metric] = _mean_std(vals)

        arm_summary["repetition_ce_curve_mean"] = _aggregate_curves([row["repetition_ce_curve"] for row in rows])
        norm_curves = [row["repetition_state_norm_curve"] for row in rows if row.get("repetition_state_norm_curve") is not None]
        arm_summary["repetition_state_norm_curve_mean"] = _aggregate_curves(norm_curves) if norm_curves else None
        arm_summary["overwrite_post_flip_curve_mean"] = _aggregate_curves([row["overwrite_post_flip_curve"] for row in rows])
        aggregate[arm] = arm_summary

    delta_metrics = (
        "val_ce_train_len",
        "val_ce_matched_time",
        "val_ce_extrap",
        "natural_repeat_ce",
        "repetition_one_shot_ce",
        "repetition_late_ce",
        "repetition_overshoot",
        "repetition_state_norm_growth",
        "overwrite_recovery_ce",
        "overwrite_stale_pref_rate",
    )
    paired_deltas: dict[str, dict[str, Any]] = {}
    contrasts = (
        ("gradient_delta_minus_baseline", "gradient_delta", "baseline"),
        ("gradient_delta_minus_token_delta", "gradient_delta", "token_delta"),
        ("gradient_delta_minus_gradient_additive", "gradient_delta", "gradient_additive"),
        ("gradient_additive_minus_baseline", "gradient_additive", "baseline"),
    )
    for name, arm_a, arm_b in contrasts:
        if arm_a in config.arms and arm_b in config.arms:
            paired_deltas[name] = _compute_paired_deltas(per_run_records, first_arm=arm_a, second_arm=arm_b, metrics=delta_metrics)

    verdict = build_falsification_verdict(aggregate, paired_deltas)
    learning_curves = _aggregate_learning_curves(arm_step_logs)

    measurements: dict[str, Any] = {
        "experiment_id": experiment_id,
        "arms": list(config.arms),
        "seeds": list(config.seeds),
        "per_run": per_run_records,
        "aggregate": aggregate,
        "paired_deltas": paired_deltas,
        "learning_curves": learning_curves,
        "verdict": verdict,
    }
    measurements_path = output_dir / "measurements.json"
    measurements_path.write_text(json.dumps(measurements, indent=2) + "\n", encoding="utf-8")

    plot_paths = render_experiment_comparison_plots(measurements, output_dir)
    summary_markdown = render_experiment_summary_markdown(settings, measurements)
    summary_path = output_dir / "summary.md"
    summary_path.write_text(summary_markdown, encoding="utf-8")

    return ExperimentResult(
        experiment_id=experiment_id,
        output_dir=output_dir,
        settings_path=settings_path,
        measurements_path=measurements_path,
        summary_path=summary_path,
        plot_paths=plot_paths,
        measurements=measurements,
    )


def _positive_steps_arg(value: str) -> int:
    try:
        return parse_positive_steps(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parse_seeds(raw: str) -> tuple[int, ...]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("seeds must be a comma-separated list of integers.")
    try:
        return tuple(int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid seed list {raw!r}: expected comma-separated integers.") from exc


def build_experiment_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="experiment",
        description="Run the controlled multi-arm Closed-Form Gradient-Delta Memory (GDM) comparison study.",
    )
    parser.add_argument("--preset", choices=_MODEL_PRESETS, default="tiny", help="Model size preset (default: tiny).")
    parser.add_argument("--tokenizer", choices=_TOKENIZER_KINDS, default="char", help="Tokenizer backend (default: char).")
    parser.add_argument("--dataset", type=Path, default=None, help="Training text file (defaults to starter corpus in ./datasets/).")
    parser.add_argument("--slug", default="gdm-study", help="Experiment output directory slug (default: gdm-study).")
    parser.add_argument("--steps", type=_positive_steps_arg, default=400, help="Optimizer steps per arm per seed (default: 400).")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16).")
    parser.add_argument("--seq-len", type=int, default=256, help="Training sequence length (default: 256).")
    parser.add_argument("--extrap-len", type=int, default=None, help="Extrapolation and probe sequence length (default: min(2*seq_len, max_pos)).")
    parser.add_argument("--lr", type=float, default=6e-4, help="Peak learning rate (default: 6e-4).")
    parser.add_argument("--min-lr", type=float, default=6e-5, help="Minimum cosine learning rate (default: 6e-5).")
    parser.add_argument("--warmup-steps", type=int, default=40, help="Linear warmup steps (default: 40).")
    parser.add_argument("--eval-interval", type=int, default=25, help="Validation evaluation step interval (default: 25).")
    parser.add_argument("--gdm-base-loss-weight", type=float, default=0.25, help="Auxiliary base-logits CE loss weight for GDM arms (default: 0.25).")
    parser.add_argument("--seeds", type=_parse_seeds, default=(42, 43, 44), help="Comma-separated random seeds (default: 42,43,44).")
    parser.add_argument("--eval-batches", type=int, default=32, help="Final held-out validation batches at training length (default: 32).")
    parser.add_argument("--extrap-batches", type=int, default=16, help="Final held-out validation batches at extrapolation length (default: 16).")
    parser.add_argument("--probe-episodes", type=int, default=16, help="Episodes per diagnostic adaptation probe (default: 16).")
    parser.add_argument("--device", default="auto", help="Execution device: auto, mps, cuda, or cpu (default: auto).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_experiment_parser().parse_args(argv)
    config = ExperimentConfig(
        preset=args.preset,
        tokenizer=args.tokenizer,
        dataset_path=args.dataset,
        slug=args.slug,
        max_steps=args.steps,
        batch_size=args.batch_size,
        sequence_length=args.seq_len,
        extrapolation_length=args.extrap_len,
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        warmup_steps=args.warmup_steps,
        eval_interval=args.eval_interval,
        gdm_base_loss_weight=args.gdm_base_loss_weight,
        seeds=args.seeds,
        eval_batches=args.eval_batches,
        extrapolation_batches=args.extrap_batches,
        num_probe_episodes=args.probe_episodes,
        device=args.device,
    )
    print(
        f"Starting GDM study: preset={config.preset} | steps={config.max_steps} | batch={config.batch_size} "
        f"| seq_len={config.sequence_length} | seeds={config.seeds} | device={config.device}",
        flush=True,
    )
    result = run_experiment(config)
    print(f"\nCompleted experiment: {result.experiment_id}")
    print(f"  settings:     {result.settings_path}")
    print(f"  measurements: {result.measurements_path}")
    print(f"  summary:      {result.summary_path}")
    for plot_path in result.plot_paths:
        print(f"  plot:         {plot_path}")
    print(f"  verdict:      {result.measurements['verdict']['overall']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
