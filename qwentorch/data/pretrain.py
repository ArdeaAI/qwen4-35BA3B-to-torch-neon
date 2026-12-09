"""Raw text corpus management, starter dataset download, and causal token batching."""

from dataclasses import dataclass
from pathlib import Path

import requests
import torch
from torch import Tensor

from qwentorch.data.tokenizer import Tokenizer
from qwentorch.runs import DEFAULT_DATASETS_ROOT

DEFAULT_DATASET_FILENAME = "tinyshakespeare.txt"
DEFAULT_DATASET_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def ensure_default_dataset(
    *,
    datasets_root: Path = DEFAULT_DATASETS_ROOT,
    url: str = DEFAULT_DATASET_URL,
    filename: str = DEFAULT_DATASET_FILENAME,
    timeout_seconds: float = 20.0,
) -> Path:
    """Return the cached starter corpus in `./datasets/`, downloading it once if missing."""
    datasets_root.mkdir(parents=True, exist_ok=True)
    target_path = datasets_root / filename
    if target_path.exists() and target_path.stat().st_size > 0:
        return target_path

    tmp_path = target_path.with_suffix(".tmp")
    try:
        response = requests.get(url, timeout=timeout_seconds)
        response.raise_for_status()
        text = response.text
        if not text.strip():
            raise RuntimeError(f"Downloaded dataset from {url} was empty.")
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(target_path)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(f"Failed to download starter corpus to {target_path}. Place a UTF-8 .txt corpus in {datasets_root}/ and pass --dataset <path>.") from exc
    return target_path


def load_corpus_text(dataset_path: Path | None, *, datasets_root: Path = DEFAULT_DATASETS_ROOT) -> tuple[Path, str]:
    """Resolve and read a UTF-8 training corpus, downloading the starter corpus if omitted."""
    resolved = ensure_default_dataset(datasets_root=datasets_root) if dataset_path is None else dataset_path
    if not resolved.exists():
        raise FileNotFoundError(f"Dataset file not found: {resolved}")
    text = resolved.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Dataset file is empty: {resolved}")
    return resolved, text


def list_datasets(datasets_root: Path = DEFAULT_DATASETS_ROOT) -> list[Path]:
    """List local text and JSONL dataset files under `./datasets/` sorted by name."""
    if not datasets_root.exists():
        return []
    return sorted(path for path in datasets_root.iterdir() if path.is_file() and path.suffix.lower() in (".txt", ".md", ".jsonl"))


@dataclass(frozen=True)
class PretrainTokenSplits:
    """Encoded contiguous token buffers for causal pre-training and validation."""

    train_tokens: Tensor
    val_tokens: Tensor

    @classmethod
    def from_text(
        cls,
        text: str,
        tokenizer: Tokenizer,
        *,
        val_fraction: float = 0.1,
        min_sequence_length: int = 2,
    ) -> "PretrainTokenSplits":
        if not (0.0 < val_fraction < 0.5):
            raise ValueError(f"val_fraction must be in (0.0, 0.5), got {val_fraction}.")
        if min_sequence_length < 2:
            raise ValueError(f"min_sequence_length must be >= 2, got {min_sequence_length}.")

        encoded = tokenizer.encode(text)
        total_tokens = len(encoded)
        split_idx = int(total_tokens * (1.0 - val_fraction))
        val_len = total_tokens - split_idx
        if split_idx < min_sequence_length or val_len < min_sequence_length:
            raise ValueError(f"Encoded corpus has {total_tokens} tokens (train={split_idx}, val={val_len}), too small for sequence_length={min_sequence_length}.")

        all_tokens = torch.tensor(encoded, dtype=torch.long)
        return cls(train_tokens=all_tokens[:split_idx].contiguous(), val_tokens=all_tokens[split_idx:].contiguous())


def sample_causal_batch(
    tokens: Tensor,
    *,
    batch_size: int,
    sequence_length: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Draw a random batch of contiguous token windows `(input_ids, labels)`.

    `Qwen4ForCausalLM` shifts logits/labels internally by 1 position, so `labels`
    matches `input_ids` with shape `(batch_size, sequence_length)`.
    """
    max_start = tokens.shape[0] - sequence_length
    if max_start < 0:
        raise ValueError(f"Token buffer length ({tokens.shape[0]}) is shorter than sequence_length ({sequence_length}).")
    offsets = torch.randint(0, max_start + 1, (batch_size,), generator=generator)
    windows = torch.stack([tokens[int(start.item()) : int(start.item()) + sequence_length] for start in offsets], dim=0)
    batch = windows.to(device=device, dtype=torch.long)
    return batch, batch
