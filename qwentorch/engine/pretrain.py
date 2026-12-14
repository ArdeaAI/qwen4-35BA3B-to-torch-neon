"""Pre-training loop, checkpoint snapshot I/O, and evaluation helpers."""

import json
import math
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from qwentorch.config import PretrainConfig, Qwen4Config
from qwentorch.data.pretrain import PretrainTokenSplits, load_corpus_text, sample_causal_batch
from qwentorch.data.tokenizer import Tokenizer, build_tokenizer, load_tokenizer, save_tokenizer
from qwentorch.engine.device import resolve_device, seed_everything
from qwentorch.model.decoder import Qwen4ForCausalLM
from qwentorch.model.moe import compute_expert_utilization
from qwentorch.runs import (
    DEFAULT_DATASETS_ROOT,
    DEFAULT_MODELS_ROOT,
    DEFAULT_RESULTS_ROOT,
    RunPaths,
    create_run_paths,
)
from qwentorch.viz.plots import render_pretrain_plots


@dataclass(frozen=True)
class PretrainStepMetrics:
    """Telemetry snapshot recorded at each pre-training optimizer step."""

    step: int
    total_loss: float
    ce_loss: float
    aux_loss: float
    mtp_loss: float | None
    val_loss: float | None
    val_ce_loss: float | None
    perplexity: float
    learning_rate: float
    grad_norm: float
    tokens_per_sec: float
    elapsed_sec: float
    expert_utilization: tuple[float, ...]
    base_ce_loss: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["expert_utilization"] = list(self.expert_utilization)
        return payload


@dataclass(frozen=True)
class PretrainResult:
    """Summary returned upon completing (or cooperatively stopping) a pre-training run."""

    run_paths: RunPaths
    model_config: Qwen4Config
    dataset_path: Path
    device: str
    final_step: int
    final_train_loss: float
    final_ce_loss: float
    final_val_ce_loss: float | None
    plot_paths: tuple[Path, ...]


def compute_cosine_lr(
    step: int,
    *,
    max_steps: int,
    warmup_steps: int,
    learning_rate: float,
    min_learning_rate: float,
) -> float:
    """Compute linear warmup + cosine annealing learning rate for 1-indexed `step`."""
    if step <= 0:
        raise ValueError(f"step must be >= 1, got {step}.")
    if warmup_steps > 0 and step <= warmup_steps:
        return learning_rate * (step / warmup_steps)
    if max_steps <= warmup_steps:
        return min_learning_rate
    progress = min(1.0, max(0.0, (step - warmup_steps) / (max_steps - warmup_steps)))
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_learning_rate + (learning_rate - min_learning_rate) * cosine_factor


def save_checkpoint(
    run_paths: RunPaths,
    *,
    model: Qwen4ForCausalLM,
    model_config: Qwen4Config,
    tokenizer: Tokenizer,
    step: int,
    stage: str = "pretrain",
    optimizer: torch.optim.Optimizer | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Atomically write `config.json`, `tokenizer.json`, and `checkpoint.pt` into `run_paths.model_dir`."""
    run_paths.ensure_dirs()
    model_config.save_json(run_paths.config_path)
    save_tokenizer(tokenizer, run_paths.tokenizer_path)

    payload: dict[str, Any] = {
        "run_id": run_paths.run_id,
        "stage": stage,
        "step": step,
        "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "metadata": dict(metadata) if metadata is not None else {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    tmp_path = run_paths.checkpoint_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(run_paths.checkpoint_path)
    return run_paths.checkpoint_path


def load_checkpoint(
    run_paths: RunPaths,
    *,
    device: str | torch.device = "cpu",
) -> tuple[Qwen4ForCausalLM, Qwen4Config, Tokenizer, dict[str, Any]]:
    """Load a saved model snapshot, its `Qwen4Config`, tokenizer, and checkpoint metadata."""
    if not run_paths.config_path.exists():
        raise FileNotFoundError(f"Missing model config at {run_paths.config_path}.")
    if not run_paths.tokenizer_path.exists():
        raise FileNotFoundError(f"Missing tokenizer file at {run_paths.tokenizer_path}.")
    if not run_paths.checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint weights at {run_paths.checkpoint_path}.")

    target_device = resolve_device(device) if isinstance(device, str) else device
    model_config = Qwen4Config.load_json(run_paths.config_path)
    tokenizer = load_tokenizer(run_paths.tokenizer_path)
    model = Qwen4ForCausalLM(model_config).to(target_device)

    payload = torch.load(run_paths.checkpoint_path, map_location=target_device, weights_only=True)
    model.load_state_dict(payload["model_state_dict"])
    metadata = {
        "run_id": payload.get("run_id", run_paths.run_id),
        "stage": payload.get("stage", "pretrain"),
        "step": int(payload.get("step", 0)),
        "metadata": payload.get("metadata", {}),
    }
    return model, model_config, tokenizer, metadata


@torch.no_grad()
def evaluate_causal_lm(
    model: Qwen4ForCausalLM,
    val_tokens: Tensor,
    *,
    batch_size: int,
    sequence_length: int,
    eval_batches: int,
    device: torch.device,
    seed: int = 0,
) -> tuple[float, float]:
    """Evaluate mean `(total_loss, ce_loss)` over `eval_batches` deterministic validation windows."""
    was_training = model.training
    model.eval()
    eval_generator = torch.Generator(device="cpu").manual_seed(seed)

    total_losses: list[float] = []
    ce_losses: list[float] = []
    try:
        for _ in range(eval_batches):
            input_ids, labels = sample_causal_batch(
                val_tokens,
                batch_size=batch_size,
                sequence_length=sequence_length,
                generator=eval_generator,
                device=device,
            )
            out = model(input_ids, labels=labels, deterministic_indexer=True)
            assert out.loss is not None and out.ce_loss is not None
            total_losses.append(float(out.loss.item()))
            ce_losses.append(float(out.ce_loss.item()))
    finally:
        model.train(was_training)

    return sum(total_losses) / len(total_losses), sum(ce_losses) / len(ce_losses)


def _resolve_model_config(pretrain_config: PretrainConfig, tokenizer: Tokenizer, override: Qwen4Config | None) -> Qwen4Config:
    if override is not None:
        return override
    base = Qwen4Config.from_preset(pretrain_config.preset, vocab_size=tokenizer.vocab_size)
    return replace(
        base,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        gdm_mode=pretrain_config.gdm_mode,
        gdm_base_loss_weight=pretrain_config.gdm_base_loss_weight,
    )


def run_pretrain(
    pretrain_config: PretrainConfig,
    *,
    model_config: Qwen4Config | None = None,
    models_root: Path = DEFAULT_MODELS_ROOT,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    datasets_root: Path = DEFAULT_DATASETS_ROOT,
    eval_batches: int = 4,
    on_step: Callable[[PretrainStepMetrics], None] | None = None,
    stop_event: threading.Event | None = None,
) -> PretrainResult:
    """Execute end-to-end causal pre-training, snapshot saving, telemetry logging, and plotting."""
    if eval_batches <= 0:
        raise ValueError(f"eval_batches must be positive, got {eval_batches}.")

    seed_everything(pretrain_config.seed)
    device = resolve_device(pretrain_config.device)

    dataset_path, corpus_text = load_corpus_text(pretrain_config.dataset_path, datasets_root=datasets_root)
    tokenizer = build_tokenizer(pretrain_config.tokenizer, corpus_text=corpus_text)
    resolved_model_config = _resolve_model_config(pretrain_config, tokenizer, model_config)

    if pretrain_config.sequence_length > resolved_model_config.max_position_embeddings:
        raise ValueError(f"sequence_length ({pretrain_config.sequence_length}) exceeds model max_position_embeddings ({resolved_model_config.max_position_embeddings}).")

    splits = PretrainTokenSplits.from_text(
        corpus_text,
        tokenizer,
        min_sequence_length=pretrain_config.sequence_length,
    )
    run_paths = create_run_paths(pretrain_config.slug, models_root=models_root, results_root=results_root)

    model = Qwen4ForCausalLM(resolved_model_config).to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=pretrain_config.learning_rate,
        weight_decay=pretrain_config.weight_decay,
    )

    train_generator = torch.Generator(device="cpu").manual_seed(pretrain_config.seed)
    tokens_per_step = pretrain_config.batch_size * (pretrain_config.sequence_length - 1)
    records: list[dict[str, Any]] = []
    start_time = time.perf_counter()
    last_metrics: PretrainStepMetrics | None = None

    with run_paths.metrics_path.open("w", encoding="utf-8") as metrics_file:
        for step in range(1, pretrain_config.max_steps + 1):
            if stop_event is not None and stop_event.is_set():
                break

            step_start = time.perf_counter()
            lr = compute_cosine_lr(
                step,
                max_steps=pretrain_config.max_steps,
                warmup_steps=pretrain_config.warmup_steps,
                learning_rate=pretrain_config.learning_rate,
                min_learning_rate=pretrain_config.min_learning_rate,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            input_ids, labels = sample_causal_batch(
                splits.train_tokens,
                batch_size=pretrain_config.batch_size,
                sequence_length=pretrain_config.sequence_length,
                generator=train_generator,
                device=device,
            )

            optimizer.zero_grad(set_to_none=True)
            out = model(input_ids, labels=labels)
            assert out.loss is not None and out.ce_loss is not None and out.aux_loss is not None
            out.loss.backward()

            if pretrain_config.grad_clip_norm > 0.0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), pretrain_config.grad_clip_norm).item())
            else:
                grad_norm = float(torch.linalg.vector_norm(torch.stack([param.grad.norm() for param in model.parameters() if param.grad is not None])).item())
            optimizer.step()

            util_tensor = compute_expert_utilization(
                out.router_logits,
                num_experts=resolved_model_config.num_experts,
                top_k=resolved_model_config.num_experts_per_tok,
            )

            should_eval = step == 1 or step == pretrain_config.max_steps or (step % pretrain_config.eval_interval == 0)
            val_loss: float | None = None
            val_ce_loss: float | None = None
            if should_eval:
                val_loss, val_ce_loss = evaluate_causal_lm(
                    model,
                    splits.val_tokens,
                    batch_size=pretrain_config.batch_size,
                    sequence_length=pretrain_config.sequence_length,
                    eval_batches=eval_batches,
                    device=device,
                    seed=pretrain_config.seed + 10_000,
                )

            now = time.perf_counter()
            step_elapsed = max(now - step_start, 1e-6)
            ce_val = float(out.ce_loss.item())
            metrics = PretrainStepMetrics(
                step=step,
                total_loss=float(out.loss.item()),
                ce_loss=ce_val,
                aux_loss=float(out.aux_loss.item()),
                mtp_loss=float(out.mtp_loss.item()) if out.mtp_loss is not None else None,
                val_loss=val_loss,
                val_ce_loss=val_ce_loss,
                perplexity=math.exp(min(ce_val, 20.0)),
                learning_rate=lr,
                grad_norm=grad_norm,
                tokens_per_sec=tokens_per_step / step_elapsed,
                elapsed_sec=now - start_time,
                expert_utilization=tuple(round(float(x), 6) for x in util_tensor.cpu().tolist()),
                base_ce_loss=float(out.base_ce_loss.item()) if out.base_ce_loss is not None else None,
            )
            last_metrics = metrics
            row_dict = metrics.to_dict()
            records.append(row_dict)
            metrics_file.write(json.dumps(row_dict) + "\n")
            metrics_file.flush()

            if on_step is not None:
                on_step(metrics)

            if step % pretrain_config.save_interval == 0 and step < pretrain_config.max_steps:
                save_checkpoint(
                    run_paths,
                    model=model,
                    model_config=resolved_model_config,
                    tokenizer=tokenizer,
                    step=step,
                    stage="pretrain",
                    optimizer=optimizer,
                    metadata={"dataset_path": str(dataset_path), "preset": pretrain_config.preset},
                )

    if last_metrics is None:
        raise RuntimeError("Pre-training terminated before completing a single step.")

    save_checkpoint(
        run_paths,
        model=model,
        model_config=resolved_model_config,
        tokenizer=tokenizer,
        step=last_metrics.step,
        stage="pretrain",
        optimizer=optimizer,
        metadata={"dataset_path": str(dataset_path), "preset": pretrain_config.preset},
    )

    plot_paths = render_pretrain_plots(records, run_paths.results_dir, run_id=run_paths.run_id)

    summary = {
        "run_id": run_paths.run_id,
        "stage": "pretrain",
        "preset": pretrain_config.preset,
        "gdm_mode": resolved_model_config.gdm_mode,
        "tokenizer": tokenizer.kind,
        "vocab_size": tokenizer.vocab_size,
        "dataset_path": str(dataset_path),
        "device": str(device),
        "final_step": last_metrics.step,
        "final_train_loss": last_metrics.total_loss,
        "final_ce_loss": last_metrics.ce_loss,
        "final_val_ce_loss": last_metrics.val_ce_loss,
        "final_perplexity": last_metrics.perplexity,
        "parameter_breakdown": model.parameter_breakdown(),
        "plots": [str(path) for path in plot_paths],
    }
    run_paths.summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return PretrainResult(
        run_paths=run_paths,
        model_config=resolved_model_config,
        dataset_path=dataset_path,
        device=str(device),
        final_step=last_metrics.step,
        final_train_loss=last_metrics.total_loss,
        final_ce_loss=last_metrics.ce_loss,
        final_val_ce_loss=last_metrics.val_ce_loss,
        plot_paths=plot_paths,
    )
