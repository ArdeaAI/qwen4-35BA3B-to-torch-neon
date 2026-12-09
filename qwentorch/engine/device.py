"""Execution device selection and deterministic seeding."""

import random

import torch


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve `auto`, `cuda`, `mps`, or `cpu` with explicit validation."""
    normalized = requested.strip().lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if normalized == "cpu":
        return torch.device("cpu")
    if normalized == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("Requested device 'mps', but MPS is not available on this host.")
        return torch.device("mps")
    if normalized == "cuda" or normalized.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise ValueError(f"Requested device {requested!r}, but CUDA is not available on this host.")
        return torch.device(normalized)
    raise ValueError(f"Unsupported device {requested!r}; expected 'auto', 'mps', 'cuda', or 'cpu'.")


def seed_everything(seed: int) -> None:
    """Seed Python and PyTorch RNGs for reproducible local runs."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
