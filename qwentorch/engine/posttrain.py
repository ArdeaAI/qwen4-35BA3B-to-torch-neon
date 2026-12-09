"""Post-training engines: Supervised Fine-Tuning (SFT) and Direct Preference Optimization (DPO)."""

import copy
import json
import random
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from qwentorch.config import PostTrainConfig, PostTrainStage, Qwen4Config
from qwentorch.data.posttrain import (
    collate_sft_batch,
    encode_dpo_example,
    encode_sft_example,
    load_dpo_examples,
    load_sft_examples,
)
from qwentorch.engine.device import resolve_device, seed_everything
from qwentorch.engine.pretrain import compute_cosine_lr, load_checkpoint, save_checkpoint
from qwentorch.model.moe import compute_expert_utilization, load_balancing_loss_func
from qwentorch.runs import (
    DEFAULT_DATASETS_ROOT,
    DEFAULT_MODELS_ROOT,
    DEFAULT_RESULTS_ROOT,
    RunPaths,
    create_run_paths,
    latest_run,
    resolve_run_paths,
)
from qwentorch.viz.plots import render_dpo_plots, render_sft_plots


@dataclass(frozen=True)
class DPOLossBreakdown:
    """Loss tensor and diagnostic reward/accuracy metrics for one DPO batch."""

    loss: Tensor
    chosen_reward: float
    rejected_reward: float
    reward_margin: float
    preference_accuracy: float


@dataclass(frozen=True)
class PostTrainStepMetrics:
    """Step-level telemetry record shared by SFT and DPO post-training."""

    step: int
    stage: PostTrainStage
    total_loss: float
    primary_loss: float
    aux_loss: float
    learning_rate: float
    grad_norm: float
    elapsed_sec: float
    expert_utilization: tuple[float, ...]
    chosen_reward: float | None = None
    rejected_reward: float | None = None
    reward_margin: float | None = None
    preference_accuracy: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["expert_utilization"] = list(self.expert_utilization)
        return payload


@dataclass(frozen=True)
class PostTrainResult:
    """Summary returned after SFT or DPO post-training finishes."""

    run_paths: RunPaths
    base_run_id: str
    stage: PostTrainStage
    model_config: Qwen4Config
    dataset_path: Path
    device: str
    final_step: int
    final_loss: float
    final_primary_loss: float
    final_reward_margin: float | None
    final_preference_accuracy: float | None
    plot_paths: tuple[Path, ...]


def sequence_log_probs(logits: Tensor, labels: Tensor) -> Tensor:
    """Compute per-sequence summed log-probabilities strictly over supervised (`!= -100`) assistant tokens."""
    if logits.ndim != 3:
        raise ValueError(f"Expected 3D logits (batch, seq_len, vocab), got {tuple(logits.shape)}.")
    if labels.shape != logits.shape[:2]:
        raise ValueError(f"labels shape {tuple(labels.shape)} must match logits batch/seq {tuple(logits.shape[:2])}.")

    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    response_mask = shift_labels != -100
    safe_labels = shift_labels.clamp_min(0)
    token_log_probs = F.log_softmax(shift_logits, dim=-1).gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return (token_log_probs * response_mask.to(token_log_probs.dtype)).sum(dim=-1)


def compute_dpo_loss(
    policy_chosen_logps: Tensor,
    policy_rejected_logps: Tensor,
    ref_chosen_logps: Tensor,
    ref_rejected_logps: Tensor,
    *,
    beta: float,
) -> DPOLossBreakdown:
    """Compute Rafailov et al. (2023) Direct Preference Optimization loss and implicit rewards."""
    if beta <= 0.0:
        raise ValueError(f"DPO beta must be positive, got {beta}.")

    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    margins = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(margins).mean()

    with torch.no_grad():
        accuracy = float((margins > 0.0).float().mean().item())
        mean_chosen = float(chosen_rewards.mean().item())
        mean_rejected = float(rejected_rewards.mean().item())
        mean_margin = float(margins.mean().item())

    return DPOLossBreakdown(
        loss=loss,
        chosen_reward=mean_chosen,
        rejected_reward=mean_rejected,
        reward_margin=mean_margin,
        preference_accuracy=accuracy,
    )


def _resolve_base_run(
    base_run_id: str | None,
    *,
    models_root: Path,
    results_root: Path,
) -> RunPaths:
    if base_run_id is not None:
        return resolve_run_paths(base_run_id, models_root=models_root, results_root=results_root)
    resolved = latest_run(models_root=models_root, results_root=results_root)
    if resolved is None:
        raise FileNotFoundError(f"No saved base runs found under {models_root}/. Run `uv run train` first.")
    return resolved


def _clip_or_measure_grad_norm(parameters: Any, max_norm: float) -> float:
    params = [param for param in parameters if param.grad is not None]
    if not params:
        return 0.0
    if max_norm > 0.0:
        return float(torch.nn.utils.clip_grad_norm_(params, max_norm).item())
    return float(torch.linalg.vector_norm(torch.stack([param.grad.norm() for param in params])).item())


def run_posttrain(
    config: PostTrainConfig,
    *,
    models_root: Path = DEFAULT_MODELS_ROOT,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    datasets_root: Path = DEFAULT_DATASETS_ROOT,
    on_step: Callable[[PostTrainStepMetrics], None] | None = None,
    stop_event: threading.Event | None = None,
) -> PostTrainResult:
    """Run SFT or DPO post-training starting from a saved base/SFT snapshot."""
    seed_everything(config.seed)
    device = resolve_device(config.device)

    base_paths = _resolve_base_run(config.base_run_id, models_root=models_root, results_root=results_root)
    model, model_config, tokenizer, _ = load_checkpoint(base_paths, device=device)

    if config.sequence_length > model_config.max_position_embeddings:
        raise ValueError(f"sequence_length ({config.sequence_length}) exceeds model max_position_embeddings ({model_config.max_position_embeddings}).")

    pad_token_id = model_config.pad_token_id if model_config.pad_token_id is not None else tokenizer.eos_token_id
    rng = random.Random(config.seed)

    if config.stage == "sft":
        dataset_path, raw_sft = load_sft_examples(config.dataset_path, datasets_root=datasets_root)
        encoded_sft = [encode_sft_example(ex, tokenizer, max_length=config.sequence_length) for ex in raw_sft]
        encoded_dpo = []
        reference_model = None
    else:
        dataset_path, raw_dpo = load_dpo_examples(config.dataset_path, datasets_root=datasets_root)
        encoded_dpo = [encode_dpo_example(ex, tokenizer, max_length=config.sequence_length) for ex in raw_dpo]
        encoded_sft = []
        # Frozen reference policy anchors DPO log-ratios against the starting checkpoint.
        reference_model = copy.deepcopy(model).to(device)
        reference_model.eval()
        for param in reference_model.parameters():
            param.requires_grad_(False)

    run_paths = create_run_paths(config.slug, models_root=models_root, results_root=results_root)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    min_lr = config.learning_rate * 0.1
    warmup_steps = min(5, max(1, config.max_steps // 10))
    records: list[dict[str, Any]] = []
    start_time = time.perf_counter()
    last_metrics: PostTrainStepMetrics | None = None

    with run_paths.metrics_path.open("w", encoding="utf-8") as metrics_file:
        for step in range(1, config.max_steps + 1):
            if stop_event is not None and stop_event.is_set():
                break

            lr = compute_cosine_lr(
                step,
                max_steps=config.max_steps,
                warmup_steps=warmup_steps,
                learning_rate=config.learning_rate,
                min_learning_rate=min_lr,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)

            chosen_reward: float | None = None
            rejected_reward: float | None = None
            reward_margin: float | None = None
            preference_accuracy: float | None = None

            if config.stage == "sft":
                batch_items = [rng.choice(encoded_sft) for _ in range(config.batch_size)]
                input_ids, attention_mask, labels = collate_sft_batch(batch_items, pad_token_id=pad_token_id, device=device)
                out = model(input_ids, attention_mask=attention_mask, labels=labels, deterministic_indexer=True)
                assert out.loss is not None and out.ce_loss is not None and out.aux_loss is not None

                total_loss = out.loss
                primary_loss = out.ce_loss
                aux_loss = out.aux_loss
                util_tensor = compute_expert_utilization(
                    out.router_logits,
                    num_experts=model_config.num_experts,
                    top_k=model_config.num_experts_per_tok,
                    attention_mask=attention_mask,
                )
            else:
                assert reference_model is not None
                pair_items = [rng.choice(encoded_dpo) for _ in range(config.batch_size)]
                c_ids, c_mask, c_labels = collate_sft_batch([p.chosen for p in pair_items], pad_token_id=pad_token_id, device=device)
                r_ids, r_mask, r_labels = collate_sft_batch([p.rejected for p in pair_items], pad_token_id=pad_token_id, device=device)

                policy_chosen = model(c_ids, attention_mask=c_mask, deterministic_indexer=True)
                policy_rejected = model(r_ids, attention_mask=r_mask, deterministic_indexer=True)
                pi_chosen_logps = sequence_log_probs(policy_chosen.logits, c_labels)
                pi_rejected_logps = sequence_log_probs(policy_rejected.logits, r_labels)

                with torch.no_grad():
                    ref_chosen = reference_model(c_ids, attention_mask=c_mask, deterministic_indexer=True)
                    ref_rejected = reference_model(r_ids, attention_mask=r_mask, deterministic_indexer=True)
                    ref_chosen_logps = sequence_log_probs(ref_chosen.logits, c_labels)
                    ref_rejected_logps = sequence_log_probs(ref_rejected.logits, r_labels)

                dpo = compute_dpo_loss(
                    pi_chosen_logps,
                    pi_rejected_logps,
                    ref_chosen_logps,
                    ref_rejected_logps,
                    beta=config.dpo_beta,
                )
                aux_chosen = load_balancing_loss_func(
                    policy_chosen.router_logits,
                    num_experts=model_config.num_experts,
                    top_k=model_config.num_experts_per_tok,
                    attention_mask=c_mask,
                )
                aux_rejected = load_balancing_loss_func(
                    policy_rejected.router_logits,
                    num_experts=model_config.num_experts,
                    top_k=model_config.num_experts_per_tok,
                    attention_mask=r_mask,
                )
                aux_loss = 0.5 * (aux_chosen + aux_rejected)
                primary_loss = dpo.loss
                total_loss = primary_loss + model_config.router_aux_loss_coef * aux_loss

                chosen_reward = dpo.chosen_reward
                rejected_reward = dpo.rejected_reward
                reward_margin = dpo.reward_margin
                preference_accuracy = dpo.preference_accuracy

                util_chosen = compute_expert_utilization(
                    policy_chosen.router_logits,
                    num_experts=model_config.num_experts,
                    top_k=model_config.num_experts_per_tok,
                    attention_mask=c_mask,
                )
                util_rejected = compute_expert_utilization(
                    policy_rejected.router_logits,
                    num_experts=model_config.num_experts,
                    top_k=model_config.num_experts_per_tok,
                    attention_mask=r_mask,
                )
                util_tensor = 0.5 * (util_chosen + util_rejected)

            total_loss.backward()
            grad_norm = _clip_or_measure_grad_norm(model.parameters(), config.grad_clip_norm)
            optimizer.step()

            metrics = PostTrainStepMetrics(
                step=step,
                stage=config.stage,
                total_loss=float(total_loss.item()),
                primary_loss=float(primary_loss.item()),
                aux_loss=float(aux_loss.item()),
                learning_rate=lr,
                grad_norm=grad_norm,
                elapsed_sec=time.perf_counter() - start_time,
                expert_utilization=tuple(round(float(x), 6) for x in util_tensor.cpu().tolist()),
                chosen_reward=chosen_reward,
                rejected_reward=rejected_reward,
                reward_margin=reward_margin,
                preference_accuracy=preference_accuracy,
            )
            last_metrics = metrics
            row_dict = metrics.to_dict()
            records.append(row_dict)
            metrics_file.write(json.dumps(row_dict) + "\n")
            metrics_file.flush()

            if on_step is not None:
                on_step(metrics)

            if step % config.save_interval == 0 and step < config.max_steps:
                save_checkpoint(
                    run_paths,
                    model=model,
                    model_config=model_config,
                    tokenizer=tokenizer,
                    step=step,
                    stage=config.stage,
                    optimizer=optimizer,
                    metadata={"base_run_id": base_paths.run_id, "dataset_path": str(dataset_path)},
                )

    if last_metrics is None:
        raise RuntimeError(f"Post-training ({config.stage}) terminated before completing a single step.")

    save_checkpoint(
        run_paths,
        model=model,
        model_config=model_config,
        tokenizer=tokenizer,
        step=last_metrics.step,
        stage=config.stage,
        optimizer=optimizer,
        metadata={"base_run_id": base_paths.run_id, "dataset_path": str(dataset_path)},
    )

    if config.stage == "sft":
        plot_paths = render_sft_plots(records, run_paths.results_dir, run_id=run_paths.run_id)
    else:
        plot_paths = render_dpo_plots(records, run_paths.results_dir, run_id=run_paths.run_id)

    summary = {
        "run_id": run_paths.run_id,
        "base_run_id": base_paths.run_id,
        "stage": config.stage,
        "dataset_path": str(dataset_path),
        "device": str(device),
        "final_step": last_metrics.step,
        "final_loss": last_metrics.total_loss,
        "final_primary_loss": last_metrics.primary_loss,
        "final_reward_margin": last_metrics.reward_margin,
        "final_preference_accuracy": last_metrics.preference_accuracy,
        "plots": [str(path) for path in plot_paths],
    }
    run_paths.summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return PostTrainResult(
        run_paths=run_paths,
        base_run_id=base_paths.run_id,
        stage=config.stage,
        model_config=model_config,
        dataset_path=dataset_path,
        device=str(device),
        final_step=last_metrics.step,
        final_loss=last_metrics.total_loss,
        final_primary_loss=last_metrics.primary_loss,
        final_reward_margin=last_metrics.reward_margin,
        final_preference_accuracy=last_metrics.preference_accuracy,
        plot_paths=plot_paths,
    )
