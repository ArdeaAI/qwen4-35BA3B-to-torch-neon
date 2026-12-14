"""CLI entry points for `uv run train`, `uv run prompt`, and `uv run posttrain`."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from qwentorch.config import GenerateConfig, PostTrainConfig, PretrainConfig, parse_positive_steps
from qwentorch.engine.generate import generate_from_run
from qwentorch.engine.posttrain import PostTrainStepMetrics, run_posttrain
from qwentorch.engine.pretrain import PretrainStepMetrics, run_pretrain

_MODEL_PRESETS = ("tiny", "small", "micro", "qwen4-35b-a3b")
_TOKENIZER_KINDS = ("char", "tiktoken")
_POSTTRAIN_STAGES = ("sft", "dpo")
_GDM_MODES = ("none", "gradient_delta", "gradient_additive", "token_delta")


def _positive_steps_arg(value: str) -> int:
    try:
        return parse_positive_steps(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_train_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="train", description="Pre-train a Qwen4-35B-A3B topology model from scratch.")
    parser.add_argument("--preset", choices=_MODEL_PRESETS, default="tiny", help="Model size preset (default: tiny).")
    parser.add_argument("--tokenizer", choices=_TOKENIZER_KINDS, default="char", help="Tokenizer backend (default: char).")
    parser.add_argument("--dataset", type=Path, default=None, help="Path to training text file (defaults to starter corpus in ./datasets/).")
    parser.add_argument("--slug", default="pretrain", help="Run slug appended to YYYYMMDD_HHMMSS- (default: pretrain).")
    parser.add_argument("--steps", type=_positive_steps_arg, default=PretrainConfig.max_steps, help=f"Total optimizer steps (default: {PretrainConfig.max_steps}).")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size (default: 8).")
    parser.add_argument("--seq-len", type=int, default=128, help="Context sequence length (default: 128).")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate (default: 3e-4).")
    parser.add_argument("--min-lr", type=float, default=3e-5, help="Minimum cosine learning rate (default: 3e-5).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--device", default="auto", help="Execution device: auto, mps, cuda, or cpu (default: auto).")
    parser.add_argument("--gdm-mode", choices=_GDM_MODES, default="none", help="Opt-in Gradient-Delta Memory mode (default: none).")
    parser.add_argument("--gdm-base-loss-weight", type=float, default=0.25, help="Auxiliary base-logits CE weight when GDM is enabled (default: 0.25).")
    return parser


def build_prompt_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="prompt", description="Generate text from a saved Qwen4 run snapshot.")
    parser.add_argument("text", help="Prompt text to condition generation on.")
    parser.add_argument("--run", default=None, help="Run ID under ./models/ (defaults to latest run).")
    parser.add_argument("--max-tokens", type=int, default=128, help="Maximum new tokens to generate (default: 128).")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature; 0 for greedy (default: 0.8).")
    parser.add_argument("--top-k", type=int, default=40, help="Top-k sampling filter; 0 disables (default: 40).")
    parser.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling probability mass (default: 0.95).")
    parser.add_argument("--seed", type=int, default=None, help="Optional sampling seed.")
    parser.add_argument("--device", default="auto", help="Execution device: auto, mps, cuda, or cpu (default: auto).")
    return parser


def build_posttrain_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="posttrain", description="Run SFT or DPO post-training on a saved base run.")
    parser.add_argument("--stage", choices=_POSTTRAIN_STAGES, default="sft", help="Post-training stage: sft or dpo (default: sft).")
    parser.add_argument("--base-run", default=None, help="Base run ID under ./models/ (defaults to latest run).")
    parser.add_argument("--dataset", type=Path, default=None, help="Path to SFT/DPO JSONL dataset.")
    parser.add_argument("--slug", default=None, help="Run slug (defaults to stage name).")
    parser.add_argument("--steps", type=_positive_steps_arg, default=PostTrainConfig.max_steps, help=f"Total optimizer steps (default: {PostTrainConfig.max_steps}).")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size (default: 4).")
    parser.add_argument("--seq-len", type=int, default=128, help="Context sequence length (default: 128).")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default: 1e-4).")
    parser.add_argument("--beta", type=float, default=0.1, help="DPO beta temperature (default: 0.1).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--device", default="auto", help="Execution device: auto, mps, cuda, or cpu (default: auto).")
    return parser


def _format_pretrain_step(metrics: PretrainStepMetrics, *, max_steps: int) -> str:
    step_width = max(4, len(str(max_steps)))
    val_part = f" | val_ce={metrics.val_ce_loss:.4f}" if metrics.val_ce_loss is not None else ""
    return (
        f"step {metrics.step:{step_width}d}/{max_steps} | loss={metrics.total_loss:.4f} (ce={metrics.ce_loss:.4f}, aux={metrics.aux_loss:.3f})"
        f"{val_part} | ppl={metrics.perplexity:.2f} | lr={metrics.learning_rate:.2e} | tok/s={metrics.tokens_per_sec:.0f}"
    )


def train_main(argv: Sequence[str] | None = None) -> int:
    args = build_train_parser().parse_args(argv)
    config = PretrainConfig(
        preset=args.preset,
        tokenizer=args.tokenizer,
        dataset_path=args.dataset,
        slug=args.slug,
        max_steps=args.steps,
        batch_size=args.batch_size,
        sequence_length=args.seq_len,
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        seed=args.seed,
        device=args.device,
        gdm_mode=args.gdm_mode,
        gdm_base_loss_weight=args.gdm_base_loss_weight,
    )
    print(
        f"Starting pre-training: preset={config.preset} | tokenizer={config.tokenizer} | steps={config.max_steps}"
        f" | batch_size={config.batch_size} | seq_len={config.sequence_length} | device={config.device}",
        flush=True,
    )
    log_every = max(1, min(10, config.max_steps // 10 or 1))

    def _on_step(metrics: PretrainStepMetrics) -> None:
        if metrics.step == 1 or metrics.step == config.max_steps or metrics.val_ce_loss is not None or metrics.step % log_every == 0:
            print(_format_pretrain_step(metrics, max_steps=config.max_steps), flush=True)

    result = run_pretrain(config, on_step=_on_step)
    print(f"Completed steps: {result.final_step}/{config.max_steps}")
    print(f"Saved snapshot: {result.run_paths.model_dir}")
    print(f"Saved results:  {result.run_paths.results_dir}")
    for plot_path in result.plot_paths:
        print(f"  plot: {plot_path}")
    return 0


def prompt_main(argv: Sequence[str] | None = None) -> int:
    args = build_prompt_parser().parse_args(argv)
    config = GenerateConfig(
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=None if args.top_k == 0 else args.top_k,
        top_p=args.top_p,
        seed=args.seed,
        device=args.device,
    )

    prompt_emitted = False

    def _stream(chunk: str) -> None:
        nonlocal prompt_emitted
        if not prompt_emitted:
            sys.stdout.write(args.text)
            prompt_emitted = True
        sys.stdout.write(chunk)
        sys.stdout.flush()

    try:
        result = generate_from_run(args.text, config, run_id=args.run, on_token=_stream)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not prompt_emitted:
        sys.stdout.write(args.text)
    sys.stdout.write("\n")
    sys.stdout.flush()
    print(
        f"[run={result.run_id} | generated={len(result.generated_token_ids)} tokens | {result.tokens_per_sec:.1f} tok/s | eos={result.stopped_on_eos}]",
        file=sys.stderr,
    )
    return 0


def _format_posttrain_step(metrics: PostTrainStepMetrics, *, max_steps: int) -> str:
    step_width = max(4, len(str(max_steps)))
    if metrics.stage == "dpo":
        margin = metrics.reward_margin if metrics.reward_margin is not None else 0.0
        acc = metrics.preference_accuracy if metrics.preference_accuracy is not None else 0.0
        return (
            f"step {metrics.step:{step_width}d}/{max_steps} [dpo] | loss={metrics.total_loss:.4f} (dpo={metrics.primary_loss:.4f}, aux={metrics.aux_loss:.3f})"
            f" | margin={margin:+.3f} | acc={acc:.2%} | lr={metrics.learning_rate:.2e}"
        )
    return (
        f"step {metrics.step:{step_width}d}/{max_steps} [sft] | loss={metrics.total_loss:.4f} (ce={metrics.primary_loss:.4f}, aux={metrics.aux_loss:.3f})"
        f" | grad={metrics.grad_norm:.2f} | lr={metrics.learning_rate:.2e}"
    )


def posttrain_main(argv: Sequence[str] | None = None) -> int:
    args = build_posttrain_parser().parse_args(argv)
    config = PostTrainConfig(
        stage=args.stage,
        base_run_id=args.base_run,
        dataset_path=args.dataset,
        slug=args.slug or args.stage,
        max_steps=args.steps,
        batch_size=args.batch_size,
        sequence_length=args.seq_len,
        learning_rate=args.lr,
        dpo_beta=args.beta,
        seed=args.seed,
        device=args.device,
    )
    print(
        f"Starting {config.stage} post-training: steps={config.max_steps} | batch_size={config.batch_size} | seq_len={config.sequence_length} | device={config.device}",
        flush=True,
    )
    log_every = max(1, min(10, config.max_steps // 10 or 1))

    def _on_step(metrics: PostTrainStepMetrics) -> None:
        if metrics.step == 1 or metrics.step == config.max_steps or metrics.step % log_every == 0:
            print(_format_posttrain_step(metrics, max_steps=config.max_steps), flush=True)

    try:
        result = run_posttrain(config, on_step=_on_step)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Completed steps: {result.final_step}/{config.max_steps}")
    print(f"Base snapshot:  {result.base_run_id}")
    print(f"Saved snapshot: {result.run_paths.model_dir}")
    print(f"Saved results:  {result.run_paths.results_dir}")
    for plot_path in result.plot_paths:
        print(f"  plot: {plot_path}")
    return 0
