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


def _render_moe_utilization_plot(
    records: Sequence[Mapping[str, Any]],
    output_dir: Path,
    *,
    title_suffix: str,
) -> Path | None:
    util_rows = [row["expert_utilization"] for row in records if row.get("expert_utilization")]
    if not util_rows:
        return None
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
    return _save_figure(fig_moe, output_dir / "moe_expert_utilization.png")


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
    moe_plot = _render_moe_utilization_plot(records, output_dir, title_suffix=title_suffix)
    if moe_plot is not None:
        generated.append(moe_plot)

    return tuple(generated)


def render_sft_plots(
    records: Sequence[Mapping[str, Any]],
    output_dir: Path,
    *,
    run_id: str = "",
) -> tuple[Path, ...]:
    """Render SFT assistant-masked loss, optimization dynamics, and MoE balance PNGs."""
    if not records:
        raise ValueError("Cannot render SFT plots from an empty metrics sequence.")

    output_dir.mkdir(parents=True, exist_ok=True)
    title_suffix = f" ({run_id})" if run_id else ""
    steps = [int(row["step"]) for row in records]
    total_losses = [float(row["total_loss"]) for row in records]
    ce_losses = [float(row["primary_loss"]) for row in records]
    grad_norms = [float(row["grad_norm"]) for row in records]
    lrs = [float(row["learning_rate"]) for row in records]

    generated: list[Path] = []

    fig = Figure(figsize=(11, 4.4))
    ax_loss = fig.add_subplot(1, 2, 1)
    ax_loss.plot(steps, total_losses, label="SFT Total Loss", linewidth=1.8, color="#1f77b4")
    ax_loss.plot(steps, ce_losses, label="Assistant CE Loss", linewidth=1.5, linestyle="--", color="#2ca02c")
    ax_loss.set_title(f"SFT Assistant-Masked Loss{title_suffix}")
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(loc="best", fontsize=8)

    ax_dyn = fig.add_subplot(1, 2, 2)
    ax_dyn.plot(steps, grad_norms, label="Grad Norm", linewidth=1.6, color="#8c564b")
    ax_dyn.set_title(f"SFT Grad Norm & LR{title_suffix}")
    ax_dyn.set_xlabel("Step")
    ax_dyn.set_ylabel("Grad Norm", color="#8c564b")
    ax_dyn.grid(True, alpha=0.3)

    ax_lr = ax_dyn.twinx()
    ax_lr.plot(steps, lrs, label="Learning Rate", linewidth=1.4, linestyle=":", color="#17becf")
    ax_lr.set_ylabel("LR", color="#17becf")
    generated.append(_save_figure(fig, output_dir / "sft_loss_and_dynamics.png"))

    moe_plot = _render_moe_utilization_plot(records, output_dir, title_suffix=title_suffix)
    if moe_plot is not None:
        generated.append(moe_plot)
    return tuple(generated)


def render_dpo_plots(
    records: Sequence[Mapping[str, Any]],
    output_dir: Path,
    *,
    run_id: str = "",
) -> tuple[Path, ...]:
    """Render DPO loss, preference accuracy, implicit rewards/margins, and MoE balance PNGs."""
    if not records:
        raise ValueError("Cannot render DPO plots from an empty metrics sequence.")

    output_dir.mkdir(parents=True, exist_ok=True)
    title_suffix = f" ({run_id})" if run_id else ""
    steps = [int(row["step"]) for row in records]
    dpo_losses = [float(row["primary_loss"]) for row in records]
    accuracies = [float(row.get("preference_accuracy", 0.0)) for row in records]
    chosen_rewards = [float(row.get("chosen_reward", 0.0)) for row in records]
    rejected_rewards = [float(row.get("rejected_reward", 0.0)) for row in records]
    margins = [float(row.get("reward_margin", 0.0)) for row in records]

    generated: list[Path] = []

    fig_loss = Figure(figsize=(11, 4.4))
    ax_loss = fig_loss.add_subplot(1, 2, 1)
    ax_loss.plot(steps, dpo_losses, label="DPO Loss", linewidth=1.8, color="#1f77b4")
    ax_loss.axhline(0.693147, color="#7f7f7f", linestyle="--", linewidth=1.2, label="Random Baseline (ln 2)")
    ax_loss.set_title(f"DPO Preference Loss{title_suffix}")
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(loc="best", fontsize=8)

    ax_acc = fig_loss.add_subplot(1, 2, 2)
    ax_acc.plot(steps, accuracies, label="Chosen > Rejected Accuracy", linewidth=1.8, color="#2ca02c")
    ax_acc.set_ylim(-0.05, 1.05)
    ax_acc.set_title(f"DPO Preference Accuracy{title_suffix}")
    ax_acc.set_xlabel("Step")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend(loc="best", fontsize=8)
    generated.append(_save_figure(fig_loss, output_dir / "dpo_loss_and_accuracy.png"))

    fig_rew = Figure(figsize=(11, 4.4))
    ax_rew = fig_rew.add_subplot(1, 2, 1)
    ax_rew.plot(steps, chosen_rewards, label="Chosen Reward", linewidth=1.8, color="#2ca02c")
    ax_rew.plot(steps, rejected_rewards, label="Rejected Reward", linewidth=1.8, color="#d62728")
    ax_rew.axhline(0.0, color="#7f7f7f", linestyle=":", linewidth=1.0)
    ax_rew.set_title(f"DPO Implicit Rewards (beta * log-ratio){title_suffix}")
    ax_rew.set_xlabel("Step")
    ax_rew.set_ylabel("Implicit Reward")
    ax_rew.grid(True, alpha=0.3)
    ax_rew.legend(loc="best", fontsize=8)

    ax_margin = fig_rew.add_subplot(1, 2, 2)
    ax_margin.plot(steps, margins, label="Reward Margin (Chosen - Rejected)", linewidth=1.8, color="#9467bd")
    ax_margin.axhline(0.0, color="#7f7f7f", linestyle=":", linewidth=1.0)
    ax_margin.set_title(f"DPO Reward Margin{title_suffix}")
    ax_margin.set_xlabel("Step")
    ax_margin.set_ylabel("Margin")
    ax_margin.grid(True, alpha=0.3)
    ax_margin.legend(loc="best", fontsize=8)
    generated.append(_save_figure(fig_rew, output_dir / "dpo_rewards_and_margin.png"))

    moe_plot = _render_moe_utilization_plot(records, output_dir, title_suffix=title_suffix)
    if moe_plot is not None:
        generated.append(moe_plot)
    return tuple(generated)


_ARM_STYLES: dict[str, tuple[str, str, str]] = {
    "baseline": ("Baseline (Qwen4)", "#4d4d4d", "--"),
    "token_delta": ("Control A: Token-Delta (No Grad)", "#ff7f0e", "-."),
    "gradient_additive": ("Control B: Grad-Additive (Clark '22)", "#d62728", ":"),
    "gradient_delta": ("Ours: Gradient-Delta Memory", "#1f77b4", "-"),
}


def render_experiment_comparison_plots(
    measurements: Mapping[str, Any],
    output_dir: Path,
) -> tuple[Path, ...]:
    """Render multi-arm learning curves (vs step & wall-clock) and adaptation probe charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    arm_order: list[str] = list(measurements.get("arms", []))
    curves: Mapping[str, Any] = measurements.get("learning_curves", {})
    probes: Mapping[str, Any] = measurements.get("aggregate", {})

    # 1. Validation CE vs optimizer step and vs wall-clock seconds.
    if curves:
        fig_cmp = Figure(figsize=(11.5, 4.5))
        ax_step = fig_cmp.add_subplot(1, 2, 1)
        ax_time = fig_cmp.add_subplot(1, 2, 2)

        for arm in arm_order:
            arm_curve = curves.get(arm)
            if not arm_curve:
                continue
            label, color, linestyle = _ARM_STYLES.get(arm, (arm, "#2ca02c", "-"))
            steps = [int(x) for x in arm_curve["steps"]]
            mean_ce = [float(x) for x in arm_curve["mean_val_ce"]]
            std_ce = [float(x) for x in arm_curve["std_val_ce"]]
            mean_time = [float(x) for x in arm_curve["mean_elapsed_sec"]]

            ax_step.plot(steps, mean_ce, label=label, color=color, linestyle=linestyle, linewidth=2.0)
            ax_step.fill_between(
                steps,
                [m - s for m, s in zip(mean_ce, std_ce, strict=True)],
                [m + s for m, s in zip(mean_ce, std_ce, strict=True)],
                color=color,
                alpha=0.14,
            )

            ax_time.plot(mean_time, mean_ce, label=label, color=color, linestyle=linestyle, linewidth=2.0)
            ax_time.fill_between(
                mean_time,
                [m - s for m, s in zip(mean_ce, std_ce, strict=True)],
                [m + s for m, s in zip(mean_ce, std_ce, strict=True)],
                color=color,
                alpha=0.14,
            )

        ax_step.set_title("Held-Out Validation CE vs. Optimizer Step")
        ax_step.set_xlabel("Optimizer Step")
        ax_step.set_ylabel("Validation CE (nats/token)")
        ax_step.grid(True, alpha=0.3)
        ax_step.legend(loc="best", fontsize=8)

        ax_time.set_title("Held-Out Validation CE vs. Wall-Clock Time")
        ax_time.set_xlabel("Elapsed Training Time (s)")
        ax_time.set_ylabel("Validation CE (nats/token)")
        ax_time.grid(True, alpha=0.3)
        ax_time.legend(loc="best", fontsize=8)

        generated.append(_save_figure(fig_cmp, output_dir / "comparison_curves.png"))

    # 2. Zero-shot adaptation probes: repetition stability, state norm saturation, and belief revision.
    if probes:
        fig_probes = Figure(figsize=(15.0, 4.4))
        ax_rep = fig_probes.add_subplot(1, 3, 1)
        ax_norm = fig_probes.add_subplot(1, 3, 2)
        ax_over = fig_probes.add_subplot(1, 3, 3)

        has_norm_data = False
        for arm in arm_order:
            arm_agg = probes.get(arm)
            if not arm_agg:
                continue
            label, color, linestyle = _ARM_STYLES.get(arm, (arm, "#2ca02c", "-"))

            rep_curve = arm_agg.get("repetition_ce_curve_mean")
            if rep_curve:
                occs = list(range(1, len(rep_curve) + 1))
                ax_rep.plot(occs, rep_curve, marker="o", markersize=3.5, label=label, color=color, linestyle=linestyle, linewidth=1.9)

            norm_curve = arm_agg.get("repetition_state_norm_curve_mean")
            if norm_curve:
                has_norm_data = True
                occs_n = list(range(1, len(norm_curve) + 1))
                ax_norm.plot(occs_n, norm_curve, marker="s", markersize=3.5, label=label, color=color, linestyle=linestyle, linewidth=1.9)

            over_curve = arm_agg.get("overwrite_post_flip_curve_mean")
            if over_curve:
                occs_o = list(range(1, len(over_curve) + 1))
                ax_over.plot(occs_o, over_curve, marker="^", markersize=4.0, label=label, color=color, linestyle=linestyle, linewidth=1.9)

        ax_rep.set_title("Repetition Stability (Open-Loop Overshoot Probe)")
        ax_rep.set_xlabel("Occurrence Index n")
        ax_rep.set_ylabel("Target CE (nats/token)")
        ax_rep.grid(True, alpha=0.3)
        ax_rep.legend(loc="best", fontsize=7.5)

        ax_norm.set_title("Fast-Weight State Norm ||M_t||_F vs. Repetition")
        ax_norm.set_xlabel("Occurrence Index n")
        ax_norm.set_ylabel("Mean Head Frobenius Norm")
        ax_norm.grid(True, alpha=0.3)
        if has_norm_data:
            ax_norm.legend(loc="best", fontsize=7.5)
        else:
            ax_norm.text(0.5, 0.5, "No fast-weight state arms", ha="center", va="center", transform=ax_norm.transAxes)

        ax_over.set_title("Belief Revision (Post-Flip Target B Recovery)")
        ax_over.set_xlabel("Post-Flip Occurrence Index")
        ax_over.set_ylabel("New Target CE (nats/token)")
        ax_over.grid(True, alpha=0.3)
        ax_over.legend(loc="best", fontsize=7.5)

        generated.append(_save_figure(fig_probes, output_dir / "adaptation_probes.png"))

    return tuple(generated)
