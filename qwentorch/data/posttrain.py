"""SFT (assistant-masked) and DPO (chosen/rejected pair) datasets and batch collation."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from qwentorch.data.tokenizer import Tokenizer
from qwentorch.runs import DEFAULT_DATASETS_ROOT

DEFAULT_SFT_FILENAME = "starter_sft.jsonl"
DEFAULT_DPO_FILENAME = "starter_dpo.jsonl"

_STARTER_SFT_ROWS: tuple[dict[str, str], ...] = (
    {"prompt": "Greet the user politely.", "response": "Good morrow, friend. How may I assist thee today?"},
    {"prompt": "Explain what attention does.", "response": "Attention lets each token weigh earlier tokens in the context window."},
    {"prompt": "What is a Mixture of Experts?", "response": "A router picks a small subset of feed-forward experts for each token."},
    {"prompt": "Describe Gated DeltaNet briefly.", "response": "It updates a fixed-size recurrent memory using gated delta corrections."},
    {"prompt": "Why use sparse attention?", "response": "Sparse attention selects the most relevant past blocks to keep long context fast."},
    {"prompt": "What does pre-training teach?", "response": "Pre-training teaches the model next-token prediction over broad raw text."},
    {"prompt": "What does post-training add?", "response": "Post-training teaches instruction following and aligns responses with preferences."},
    {"prompt": "How does SFT differ from pre-training?", "response": "SFT masks prompt tokens so loss is computed only on assistant response tokens."},
    {"prompt": "How does DPO align a model?", "response": "DPO raises the probability of chosen replies over rejected replies relative to a reference model."},
    {"prompt": "Summarize RoPE in one line.", "response": "RoPE rotates query and key subspaces so dot products depend on relative position."},
    {"prompt": "Why keep a shared expert?", "response": "A shared expert captures common patterns while routed experts specialize."},
    {"prompt": "What is perplexity?", "response": "Perplexity is the exponential of cross-entropy loss, measuring next-token uncertainty."},
    {"prompt": "Give a short farewell.", "response": "Fare thee well, and may thy gradients stay finite."},
    {"prompt": "Why clip gradients during training?", "response": "Gradient clipping bounds step magnitudes to prevent sudden loss spikes."},
    {"prompt": "What is a residual connection?", "response": "A residual connection adds a block output back into the highway so gradients flow cleanly."},
    {"prompt": "Why use cosine learning rate decay?", "response": "Cosine decay starts fast after warmup and smoothly settles weights near a minimum."},
)

_STARTER_DPO_ROWS: tuple[dict[str, str], ...] = (
    {
        "prompt": "Greet the user politely.",
        "chosen": "Hello! How can I help you today?",
        "rejected": "what do you want.",
    },
    {
        "prompt": "Explain what attention does.",
        "chosen": "Attention scores earlier tokens so each step can gather relevant context.",
        "rejected": "Attention is just random numbers multiplied together with no meaning.",
    },
    {
        "prompt": "What is a Mixture of Experts?",
        "chosen": "MoE routes each token to a few specialized experts instead of activating every weight.",
        "rejected": "MoE runs every weight twice and discards the answer.",
    },
    {
        "prompt": "How does SFT mask loss?",
        "chosen": "SFT sets prompt label positions to -100 so only assistant tokens receive loss.",
        "rejected": "SFT trains only on the user prompt and ignores the answer.",
    },
    {
        "prompt": "How does DPO work?",
        "chosen": "DPO increases the log-ratio margin of chosen answers over rejected answers.",
        "rejected": "DPO deletes the reference model and maximizes random token entropy.",
    },
    {
        "prompt": "Why use Gated DeltaNet?",
        "chosen": "Gated DeltaNet tracks history in constant memory for linear-time decoding.",
        "rejected": "Gated DeltaNet stores an infinite table that grows forever.",
    },
    {
        "prompt": "Why clip gradients?",
        "chosen": "Clipping limits large gradient norms so optimizer updates remain stable.",
        "rejected": "Clipping zeroes every gradient so the weights never move.",
    },
    {
        "prompt": "What is perplexity?",
        "chosen": "Perplexity equals exp(cross_entropy) and reflects effective branching factor.",
        "rejected": "Perplexity is the number of layers in the neural network.",
    },
    {
        "prompt": "Give a short farewell.",
        "chosen": "Goodbye, and happy training!",
        "rejected": "go away now",
    },
    {
        "prompt": "Why keep a shared expert?",
        "chosen": "The shared expert handles universal features while sparse experts specialize.",
        "rejected": "The shared expert is disabled during both training and inference.",
    },
    {
        "prompt": "What does partial RoPE do?",
        "chosen": "Partial RoPE rotates a fraction of head dimensions while leaving the rest unrotated.",
        "rejected": "Partial RoPE removes all positional information from attention.",
    },
    {
        "prompt": "Why track MoE expert utilization?",
        "chosen": "Utilization shows whether routing stays balanced or collapses onto a few experts.",
        "rejected": "Utilization only measures disk space on the hard drive.",
    },
)


@dataclass(frozen=True)
class SFTExample:
    """Single prompt/response instruction pair for Supervised Fine-Tuning."""

    prompt: str
    response: str


@dataclass(frozen=True)
class DPOExample:
    """Single preference triple `(prompt, chosen, rejected)` for Direct Preference Optimization."""

    prompt: str
    chosen: str
    rejected: str


@dataclass(frozen=True)
class EncodedSFTExample:
    """Tokenized SFT pair with `-100` mask over prompt positions."""

    input_ids: tuple[int, ...]
    labels: tuple[int, ...]


@dataclass(frozen=True)
class EncodedDPOExample:
    """Tokenized chosen and rejected responses sharing the same masked prompt prefix."""

    chosen: EncodedSFTExample
    rejected: EncodedSFTExample


def format_sft_prompt(prompt: str) -> str:
    """Apply the canonical plain-text chat prompt template used for SFT, DPO, and prompting."""
    return f"User: {prompt.strip()}\nAssistant: "


def ensure_default_sft_dataset(*, datasets_root: Path = DEFAULT_DATASETS_ROOT) -> Path:
    """Materialize the starter SFT JSONL dataset in `./datasets/` if not already present."""
    datasets_root.mkdir(parents=True, exist_ok=True)
    target = datasets_root / DEFAULT_SFT_FILENAME
    if not target.exists() or target.stat().st_size == 0:
        lines = [json.dumps(row) for row in _STARTER_SFT_ROWS]
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def ensure_default_dpo_dataset(*, datasets_root: Path = DEFAULT_DATASETS_ROOT) -> Path:
    """Materialize the starter DPO JSONL dataset in `./datasets/` if not already present."""
    datasets_root.mkdir(parents=True, exist_ok=True)
    target = datasets_root / DEFAULT_DPO_FILENAME
    if not target.exists() or target.stat().st_size == 0:
        lines = [json.dumps(row) for row in _STARTER_DPO_ROWS]
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def load_sft_examples(dataset_path: Path | None, *, datasets_root: Path = DEFAULT_DATASETS_ROOT) -> tuple[Path, list[SFTExample]]:
    """Load and validate JSONL `{"prompt": ..., "response": ...}` records."""
    resolved = ensure_default_sft_dataset(datasets_root=datasets_root) if dataset_path is None else dataset_path
    if not resolved.exists():
        raise FileNotFoundError(f"SFT dataset file not found: {resolved}")

    examples: list[SFTExample] = []
    for line_no, raw_line in enumerate(resolved.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict) or "prompt" not in payload or "response" not in payload:
            raise ValueError(f"Invalid SFT record at {resolved}:{line_no}; expected JSON object with 'prompt' and 'response'.")
        prompt = str(payload["prompt"]).strip()
        response = str(payload["response"]).strip()
        if not prompt or not response:
            raise ValueError(f"Empty prompt or response in {resolved}:{line_no}.")
        examples.append(SFTExample(prompt=prompt, response=response))

    if not examples:
        raise ValueError(f"SFT dataset contains no records: {resolved}")
    return resolved, examples


def load_dpo_examples(dataset_path: Path | None, *, datasets_root: Path = DEFAULT_DATASETS_ROOT) -> tuple[Path, list[DPOExample]]:
    """Load and validate JSONL `{"prompt": ..., "chosen": ..., "rejected": ...}` records."""
    resolved = ensure_default_dpo_dataset(datasets_root=datasets_root) if dataset_path is None else dataset_path
    if not resolved.exists():
        raise FileNotFoundError(f"DPO dataset file not found: {resolved}")

    examples: list[DPOExample] = []
    for line_no, raw_line in enumerate(resolved.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        payload = json.loads(line)
        required = ("prompt", "chosen", "rejected")
        if not isinstance(payload, dict) or any(key not in payload for key in required):
            raise ValueError(f"Invalid DPO record at {resolved}:{line_no}; expected JSON object with 'prompt', 'chosen', and 'rejected'.")
        prompt = str(payload["prompt"]).strip()
        chosen = str(payload["chosen"]).strip()
        rejected = str(payload["rejected"]).strip()
        if not prompt or not chosen or not rejected:
            raise ValueError(f"Empty prompt/chosen/rejected field in {resolved}:{line_no}.")
        examples.append(DPOExample(prompt=prompt, chosen=chosen, rejected=rejected))

    if not examples:
        raise ValueError(f"DPO dataset contains no records: {resolved}")
    return resolved, examples


def encode_sft_example(example: SFTExample, tokenizer: Tokenizer, *, max_length: int) -> EncodedSFTExample:
    """Encode an SFT example with `-100` labels over all prompt tokens and supervision over response + EOS."""
    if max_length < 2:
        raise ValueError(f"max_length must be >= 2, got {max_length}.")

    prompt_ids = tokenizer.encode(format_sft_prompt(example.prompt))
    response_ids = [*tokenizer.encode(example.response), tokenizer.eos_token_id]

    input_ids = (prompt_ids + response_ids)[:max_length]
    labels = ([-100] * len(prompt_ids) + response_ids)[:max_length]

    # Because Qwen4ForCausalLM shifts labels by 1, labels[1:] must contain at least one supervised response token.
    if len(input_ids) < 2 or not any(label != -100 for label in labels[1:]):
        raise ValueError(f"max_length={max_length} leaves zero supervised assistant tokens for prompt of {len(prompt_ids)} tokens.")
    return EncodedSFTExample(input_ids=tuple(input_ids), labels=tuple(labels))


def encode_dpo_example(example: DPOExample, tokenizer: Tokenizer, *, max_length: int) -> EncodedDPOExample:
    """Encode a DPO preference pair using identical prompt masking for chosen and rejected completions."""
    chosen = encode_sft_example(SFTExample(prompt=example.prompt, response=example.chosen), tokenizer, max_length=max_length)
    rejected = encode_sft_example(SFTExample(prompt=example.prompt, response=example.rejected), tokenizer, max_length=max_length)
    return EncodedDPOExample(chosen=chosen, rejected=rejected)


def collate_sft_batch(
    examples: Sequence[EncodedSFTExample],
    *,
    pad_token_id: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Right-pad a batch of encoded SFT sequences into `(input_ids, attention_mask, labels)`."""
    if not examples:
        raise ValueError("Cannot collate an empty batch.")

    max_len = max(len(item.input_ids) for item in examples)
    batch_size = len(examples)

    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    labels = torch.full((batch_size, max_len), -100, dtype=torch.long)

    for row_idx, item in enumerate(examples):
        seq_len = len(item.input_ids)
        input_ids[row_idx, :seq_len] = torch.tensor(item.input_ids, dtype=torch.long)
        attention_mask[row_idx, :seq_len] = 1
        labels[row_idx, :seq_len] = torch.tensor(item.labels, dtype=torch.long)

    return input_ids.to(device), attention_mask.to(device), labels.to(device)
