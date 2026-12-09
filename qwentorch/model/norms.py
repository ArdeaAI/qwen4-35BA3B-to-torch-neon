"""Normalization primitives for Qwen4-35B-A3B."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from qwentorch.config import OutputGateType


class Qwen4RMSNorm(nn.Module):
    """1-centered RMSNorm with optional per-group normalization.

    Weights are zero-initialized and applied as `(1.0 + weight)` in float32 before
    casting back to the input dtype, matching Qwen4's numerical convention.
    Setting `group_size` normalizes each residual stream independently within a
    flattened hyper-connection tensor.
    """

    def __init__(self, hidden_size: int, *, group_size: int | None = None, eps: float = 1e-6) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}.")
        if group_size is not None and (group_size <= 0 or hidden_size % group_size != 0):
            raise ValueError(f"hidden_size ({hidden_size}) must be evenly divisible by positive group_size ({group_size}).")

        self.hidden_size = hidden_size
        self.group_size = group_size
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def _normalize(self, x: Tensor) -> Tensor:
        if self.group_size is not None:
            x = x.reshape(*x.shape[:-1], -1, self.group_size)
        normalized = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normalized.flatten(-2) if self.group_size is not None else normalized

    def forward(self, hidden_states: Tensor) -> Tensor:
        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected last dimension {self.hidden_size}, got {hidden_states.shape[-1]}.")
        normalized = self._normalize(hidden_states.float())
        scaled = normalized * (1.0 + self.weight.float())
        return scaled.type_as(hidden_states)

    def extra_repr(self) -> str:
        return f"hidden_size={self.hidden_size}, group_size={self.group_size}, eps={self.eps}"


class Qwen4RMSNormGated(nn.Module):
    """RMSNorm followed by an elementwise activation gate (used in Gated DeltaNet).

    Unlike `Qwen4RMSNorm`, weights are 1-initialized and multiplied directly after
    normalization, followed by `activation(gate)` computed in float32.
    """

    def __init__(self, hidden_size: int, *, eps: float = 1e-6, activation: OutputGateType = "silu") -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}.")
        if activation not in ("silu", "sigmoid"):
            raise ValueError(f"Unsupported gate activation {activation!r}; expected 'silu' or 'sigmoid'.")

        self.hidden_size = hidden_size
        self.eps = eps
        self.activation: OutputGateType = activation
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, hidden_states: Tensor, gate: Tensor) -> Tensor:
        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected last dimension {self.hidden_size}, got {hidden_states.shape[-1]}.")
        if gate.shape != hidden_states.shape:
            raise ValueError(f"Gate shape {tuple(gate.shape)} must match hidden_states shape {tuple(hidden_states.shape)}.")

        input_dtype = hidden_states.dtype
        hidden_fp32 = hidden_states.float()
        variance = hidden_fp32.pow(2).mean(dim=-1, keepdim=True)
        normalized = (hidden_fp32 * torch.rsqrt(variance + self.eps)).to(input_dtype)
        weighted = self.weight * normalized

        gate_fp32 = gate.float()
        activated_gate = F.silu(gate_fp32) if self.activation == "silu" else torch.sigmoid(gate_fp32)
        return (weighted * activated_gate).to(input_dtype)

    def extra_repr(self) -> str:
        return f"hidden_size={self.hidden_size}, eps={self.eps}, activation={self.activation!r}"
