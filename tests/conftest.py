"""Shared pytest fixtures for qwentorch."""

import pytest
import torch

from qwentorch.config import Qwen4Config


@pytest.fixture
def micro_config() -> Qwen4Config:
    """Small deterministic Qwen4Config covering every architectural feature."""
    return Qwen4Config.micro()


@pytest.fixture(autouse=True)
def deterministic_torch_seed() -> None:
    """Keep unit tests deterministic across runs."""
    torch.manual_seed(0)
