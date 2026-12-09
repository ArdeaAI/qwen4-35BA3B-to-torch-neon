"""Headless, thread-safe matplotlib reports for training and MoE diagnostics."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def load_metrics_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load step-level metric records written during a training run."""
    records: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line:
            records.append(json.loads(line))
    return records


def _save_figure(fig: Figure, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = FigureCanvasAgg(fig)
    fig.tight_layout()
    canvas.print_figure(str(output_path), dpi=140)
    return output_path


def render_pretrain_plots(
    records: Sequence[Mapping[str, Any]],
    output_dir: Path,
    *,
    run_id: str = "",
) -> tuple[Path, ...]:
    """Render loss/perplexity, optimization dynamics, and MoE utilization PNG charts."""
    if not records:
        raise ValueError("Cannot render pre-training plots from an empty metrics sequence.")

    output_dir.mkdir(parents=True, exist_ok=True)
    title_suffix = f" ({run_id})" if run_id else ""

    steps = [int(row["step"]) for row in records]
    total_losses = [float(row["total_loss"]) for row in records]
    ce_losses = [float(row["ce_loss"]) for row in records]
    aux_losses = [float(row["aux_loss"]) for row in records]
    perplexities = [float(row["perplexity"]) for row in records]
    lrs = [float(row["learning_rate"]) for row in records]
    grad_norms = [float(row["grad_norm"]) for row in records]

    val_steps = [int(row["step"]) for row in records if row.get("val_ce_loss") is not None]
    val_ce_losses = [float(row["val_ce_loss"]) for row in records if row.get("val_ce_loss") is not None]

    generated: list[Path] = []

    # 1. Loss, validation CE, perplexity, and MoE auxiliary load-balancing loss.
    fig_loss = Figure(figsize=(11, 4.5))
    ax_loss = fig_loss.add_subplot(1, 2, 1)
    ax_loss.plot(steps, total_losses, label="Train Total Loss", linewidth=1.8, color="#1f77b4")
    ax_loss.plot(steps, ce_losses, label="Train CE Loss", linewidth=1.4, linestyle="--", color="#2ca02c")
    if val_steps:
        ax_loss.plot(val_steps, val_ce_losses, label="Val CE Loss", marker="o", markersize=4, linewidth=1.6, color="#d62728")
    ax_loss.set_title(f"Pre-Training Loss{title_suffix}")
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(loc="best", fontsize=8)

    ax_ppl = fig_loss.add_subplot(1, 2, 2)
    ax_ppl.plot(steps, perplexities, label="Train Perplexity", linewidth=1.8, color="#9467bd")
    ax_ppl.set_title(f"Perplexity & MoE Aux Loss{title_suffix}")
    ax_ppl.set_xlabel("Step")
    ax_ppl.set_ylabel("Perplexity", color="#9467bd")
    ax_ppl.grid(True, alpha=0.3)

    ax_aux = ax_ppl.twinx()
    ax_aux.plot(steps, aux_losses, label="MoE Aux Loss", linewidth=1.4, linestyle=":", color="#ff7f0e")
    ax_aux.set_ylabel("MoE Aux Loss", color="#ff7f0e")

    lines_left, labels_left = ax_ppl.get_legend_handles_labels()
    lines_right, labels_right = ax_aux.get_legend_handles_labels()
    ax_ppl.legend(lines_left + lines_right, labels_left + labels_right, loc="best", fontsize=8)
    generated.append(_save_figure(fig_loss, output_dir / "loss_and_perplexity.png"))

    # 2. Learning rate schedule and gradient norm stability.
    fig_opt = Figure(figsize=(11, 4.2))
    ax_lr = fig_opt.add_subplot(1, 2, 1)
    ax_lr.plot(steps, lrs, linewidth=1.8, color="#17becf")
    ax_lr.set_title(f"Learning Rate Schedule{title_suffix}")
    ax_lr.set_xlabel("Step")
    ax_lr.set_ylabel("LR")
    ax_lr.grid(True, alpha=0.3)

    ax_grad = fig_opt.add_subplot(1, 2, 2)
    ax_grad.plot(steps, grad_norms, linewidth=1.6, color="#8c564b")
    ax_grad.set_title(f"Gradient L2 Norm (Pre-Clip){title_suffix}")
    ax_grad.set_xlabel("Step")
    ax_grad.set_ylabel("Grad Norm")
    ax_grad.grid(True, alpha=0.3)
    generated.append(_save_figure(fig_opt, output_dir / "optimization_dynamics.png"))

    # 3. Mean MoE expert utilization vs ideal uniform balance.
    util_rows = [row["expert_utilization"] for row in records if row.get("expert_utilization")]
    if util_rows:
        num_experts = len(util_rows[0])
        mean_util = [sum(float(row[idx]) for row in util_rows) / len(util_rows) for idx in range(num_experts)]
        uniform_target = 1.0 / num_experts

        fig_moe = Figure(figsize=(8.5, 4.2))
        ax_moe = fig_moe.add_subplot(1, 1, 1)
        expert_indices = list(range(num_experts))
        ax_moe.bar(expert_indices, mean_util, color="#2b8cbe", alpha=0.85, label="Mean Routing Share")
        ax_moe.axhline(uniform_target, color="#e34a33", linestyle="--", linewidth=1.5, label=f"Uniform ({uniform_target:.3f})")
        ax_moe.set_title(f"Sparse MoE Expert Utilization{title_suffix}")
        ax_moe.set_xlabel("Expert ID")
        ax_moe.set_ylabel("Fraction of Routed Assignments")
        ax_moe.set_xticks(expert_indices if num_experts <= 32 else expert_indices[:: max(1, num_experts // 16)])
        ax_moe.grid(True, axis="y", alpha=0.3)
        ax_moe.legend(loc="best", fontsize=8)
        generated.append(_save_figure(fig_moe, output_dir / "moe_expert_utilization.png"))

    return tuple(generated)
