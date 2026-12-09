"""Partial Rotary Position Embeddings with interleaved MRoPE support."""

from typing import overload

import torch
from torch import Tensor, nn

from qwentorch.config import Qwen4Config


class Qwen4RotaryEmbedding(nn.Module):
    """Partial RoPE with Qwen4's interleaved 3-axis (T, H, W) MRoPE recomposition.

    For standard 1D text sequences, 2D `position_ids` of shape `(batch, seq_len)` are
    broadcast across all three axes, reducing cleanly to standard partial RoPE over
    the first `rotary_dim = int(head_dim * partial_rotary_factor)` head dimensions.
    """

    inv_freq: Tensor

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.rope_theta = config.rope_theta
        self.mrope_interleaved = config.mrope_interleaved
        self.mrope_section = config.mrope_section

        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _normalize_position_ids(self, position_ids: Tensor) -> Tensor:
        if position_ids.ndim == 2:
            return position_ids.unsqueeze(0).expand(3, -1, -1)
        if position_ids.ndim == 3 and position_ids.shape[0] == 3:
            return position_ids
        raise ValueError(f"position_ids must have shape (batch, seq_len) or (3, batch, seq_len), got {tuple(position_ids.shape)}.")

    def _recompose_frequencies(self, freq: Tensor) -> Tensor:
        # `freq` has shape (3, batch, seq_len, rotary_dim // 2).
        freqs_thw = freq[0].clone()
        if self.mrope_interleaved and self.mrope_section is not None:
            for axis, offset in ((1, 1), (2, 2)):
                section_end = self.mrope_section[axis] * 3
                axis_slice = slice(offset, section_end, 3)
                freqs_thw[..., axis_slice] = freq[axis, ..., axis_slice]
        return torch.cat((freqs_thw, freqs_thw), dim=-1)

    def forward(self, hidden_states: Tensor, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        """Compute `(cos, sin)` tables of shape `(batch, seq_len, rotary_dim)`."""
        pos_3d = self._normalize_position_ids(position_ids)
        inv_freq = self.inv_freq.to(device=hidden_states.device, dtype=torch.float32)
        freqs = pos_3d.to(device=hidden_states.device, dtype=torch.float32).unsqueeze(-1) * inv_freq

        cos = self._recompose_frequencies(freqs.cos())
        sin = self._recompose_frequencies(freqs.sin())
        return cos.to(dtype=hidden_states.dtype), sin.to(dtype=hidden_states.dtype)


def rotate_half(x: Tensor) -> Tensor:
    """Rotate the second half of the rotary channels into the negated first half."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rotate_partial(tensor: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    rotary_dim = cos.shape[-1]
    if tensor.shape[-1] < rotary_dim:
        raise ValueError(f"Tensor last dimension ({tensor.shape[-1]}) is smaller than rotary_dim ({rotary_dim}).")
    rotated = (tensor[..., :rotary_dim] * cos) + (rotate_half(tensor[..., :rotary_dim]) * sin)
    if rotary_dim == tensor.shape[-1]:
        return rotated
    return torch.cat((rotated, tensor[..., rotary_dim:]), dim=-1)


@overload
def apply_rotary_pos_emb(
    query: Tensor,
    key: None = None,
    *,
    cos: Tensor,
    sin: Tensor,
    unsqueeze_dim: int = 1,
) -> Tensor: ...


@overload
def apply_rotary_pos_emb(
    query: Tensor,
    key: Tensor,
    *,
    cos: Tensor,
    sin: Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[Tensor, Tensor]: ...


def apply_rotary_pos_emb(
    query: Tensor,
    key: Tensor | None = None,
    *,
    cos: Tensor,
    sin: Tensor,
    unsqueeze_dim: int = 1,
) -> Tensor | tuple[Tensor, Tensor]:
    """Apply partial RoPE to `query` (and `key` if provided), leaving trailing channels unrotated."""
    cos_broadcast = cos.unsqueeze(unsqueeze_dim)
    sin_broadcast = sin.unsqueeze(unsqueeze_dim)
    query_rotated = _rotate_partial(query, cos_broadcast, sin_broadcast)
    if key is None:
        return query_rotated
    key_rotated = _rotate_partial(key, cos_broadcast, sin_broadcast)
    return query_rotated, key_rotated
