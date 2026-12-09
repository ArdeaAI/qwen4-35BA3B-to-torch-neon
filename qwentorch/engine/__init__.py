"""Training, post-training, and autoregressive inference engines."""

from qwentorch.engine.device import resolve_device, seed_everything
from qwentorch.engine.generate import (
    GenerationResult,
    generate_from_run,
    generate_tokens,
    sample_next_token,
)
from qwentorch.engine.posttrain import (
    DPOLossBreakdown,
    PostTrainResult,
    PostTrainStepMetrics,
    compute_dpo_loss,
    run_posttrain,
    sequence_log_probs,
)
from qwentorch.engine.pretrain import (
    PretrainResult,
    PretrainStepMetrics,
    compute_cosine_lr,
    evaluate_causal_lm,
    load_checkpoint,
    run_pretrain,
    save_checkpoint,
)

__all__ = [
    "DPOLossBreakdown",
    "GenerationResult",
    "PostTrainResult",
    "PostTrainStepMetrics",
    "PretrainResult",
    "PretrainStepMetrics",
    "compute_cosine_lr",
    "compute_dpo_loss",
    "evaluate_causal_lm",
    "generate_from_run",
    "generate_tokens",
    "load_checkpoint",
    "resolve_device",
    "run_posttrain",
    "run_pretrain",
    "sample_next_token",
    "save_checkpoint",
    "seed_everything",
    "sequence_log_probs",
]
