"""Qwen Sparse Attention (QSA) with compressed block indexing and output gating.

Every 4th layer in Qwen4-35B-A3B uses full grouped-query attention paired with a
lightweight QSA token indexer that compresses consecutive key blocks of size
`indexer_compress_ratio`, selects the top `indexer_budget` historical tokens from
complete blocks (plus any unfinished trailing tokens), and gates the attention
output before `o_proj`.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from qwentorch.config import Qwen4Config
from qwentorch.model.norms import Qwen4RMSNorm
from qwentorch.model.rope import apply_rotary_pos_emb


@dataclass(frozen=True)
class QSACacheState:
    """Cached KV tensors and compressed QSA indexer state for incremental decoding."""

    key_states: Tensor
    value_states: Tensor
    compressed_keys: Tensor
    compression_tail: Tensor
    compression_mask: Tensor


def build_compression_mask(
    batch_size: int,
    query_length: int,
    *,
    device: torch.device,
    attention_mask: Tensor | None = None,
    past_compression_mask: Tensor | None = None,
) -> Tensor:
    """Build cumulative valid-token counts of shape `(batch, total_kv_len + 1)`.

    Entry `c[:, t + 1] - c[:, t]` is `1` if physical token `t` is valid and `0` if padded.
    """
    if attention_mask is None:
        if past_compression_mask is None:
            return torch.arange(query_length + 1, device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1).contiguous()
        step_offsets = torch.arange(1, query_length + 1, device=device, dtype=torch.long).unsqueeze(0)
        appended = past_compression_mask[:, -1:] + step_offsets
        return torch.cat((past_compression_mask, appended), dim=1)

    if attention_mask.ndim != 2 or attention_mask.shape[0] != batch_size:
        raise ValueError(f"attention_mask must have shape ({batch_size}, seq_len), got {tuple(attention_mask.shape)}.")

    mask_long = attention_mask.to(device=device, dtype=torch.long)
    if past_compression_mask is None:
        if mask_long.shape[1] != query_length:
            raise ValueError(f"Without cache, attention_mask length ({mask_long.shape[1]}) must equal query_length ({query_length}).")
        return F.pad(mask_long.cumsum(dim=-1), (1, 0))

    past_len = past_compression_mask.shape[1] - 1
    expected_total = past_len + query_length
    if mask_long.shape[1] == query_length:
        step_cum = past_compression_mask[:, -1:] + mask_long.cumsum(dim=-1)
        return torch.cat((past_compression_mask, step_cum), dim=1)
    if mask_long.shape[1] == expected_total:
        return F.pad(mask_long.cumsum(dim=-1), (1, 0))
    raise ValueError(f"attention_mask length ({mask_long.shape[1]}) must match query_length ({query_length}) or total kv_length ({expected_total}).")


def select_topk_indices(scores: Tensor, budget: int, *, deterministic: bool = False) -> Tensor:
    """Return top-`budget` indices along the last axis, mapping `-inf` entries to `-1`."""
    k = min(budget, scores.shape[-1])
    if k == 0:
        return scores.new_full((*scores.shape[:-1], 0), -1, dtype=torch.long)
    if deterministic:
        top_scores, indices = scores.sort(dim=-1, descending=True, stable=True)
        top_scores, indices = top_scores[..., :k], indices[..., :k]
    else:
        top_scores, indices = scores.topk(k, dim=-1)
    return indices.masked_fill(top_scores == float("-inf"), -1)


def prepare_compression_groups(
    states: Tensor,
    compression_mask: Tensor,
    *,
    group_size: int,
    tail: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Pack valid incoming states and retained tail into non-overlapping `group_size` blocks.

    Returns:
        `(groups, next_tail)` with shapes `(batch, num_candidates, group_size, dim)`
        and `(batch, group_size, dim)`.
    """
    batch_size, seq_length, dim = states.shape
    device = states.device
    num_candidates = (seq_length + group_size - 1) // group_size

    counts = compression_mask[:, -(seq_length + 1) :]
    past_groups = counts[:, :1] // group_size
    new_groups = counts[:, -1:] // group_size - past_groups

    if tail is None:
        window = states.new_zeros(batch_size, (num_candidates + 1) * group_size, dim)
    else:
        window = F.pad(tail, (0, 0, 0, num_candidates * group_size))

    slots = (counts[:, 1:] - 1 - past_groups * group_size).clamp_min(0)
    valid = counts.diff(dim=1) > 0
    window.scatter_add_(
        1,
        slots.unsqueeze(-1).expand_as(states),
        states.masked_fill(~valid.unsqueeze(-1), 0),
    )

    groups = window.unflatten(1, (-1, group_size))
    batch_indices = torch.arange(batch_size, device=device)
    next_tail = groups[batch_indices, new_groups.squeeze(1)]
    return groups[:, :-1], next_tail


def select_compression_indices(
    scores: Tensor,
    compression_mask: Tensor,
    *,
    budget: int,
    group_size: int,
    include_tail: bool = True,
    deterministic: bool = False,
) -> Tensor:
    """Select causal compressed blocks within `budget` tokens and expand to physical KV indices.

    Unavailable entries are padded with `-1`.
    """
    counts = compression_mask[:, -(scores.shape[-2] + 1) :, None]
    increments = counts.diff(dim=1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)

    # Jumps > 1 mark packed sequence boundaries when present.
    sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1).values
    first_group = sequence_starts // group_size
    complete_groups = query_counts // group_size

    candidates = torch.arange(scores.shape[-1], device=scores.device)
    invalid = (candidates < first_group) | (candidates >= complete_groups)
    masked_scores = scores.masked_fill(invalid, float("-inf"))

    group_budget = budget // group_size
    selected_groups = select_topk_indices(masked_scores, group_budget, deterministic=deterministic)

    offsets = torch.arange(group_size, device=scores.device)
    indices = (selected_groups.unsqueeze(-1) * group_size + offsets).flatten(-2).clamp_min(-1)
    if indices.shape[-1] < budget:
        indices = F.pad(indices, (0, budget - indices.shape[-1]), value=-1)

    if include_tail:
        tail = complete_groups * group_size + offsets[:-1]
        tail_valid = tail < query_counts
        indices = torch.cat((indices, tail.masked_fill(~tail_valid, -1)), dim=-1)

    # Convert valid-token ranks back to physical KV positions using the cumulative count mask.
    physical = torch.searchsorted(compression_mask, indices.flatten(1), right=True).reshape_as(indices) - 1
    return physical.masked_fill(indices < 0, -1)


def build_selection_mask(topk_indices: Tensor, kv_length: int) -> Tensor:
    """Convert selected KV indices (with `-1` sentinel) into a `(batch, query_len, kv_len)` bool mask."""
    valid = (topk_indices >= 0) & (topk_indices < kv_length)
    safe_indices = torch.where(valid, topk_indices, kv_length)
    selection_mask = torch.zeros(*topk_indices.shape[:-1], kv_length + 1, dtype=torch.bool, device=topk_indices.device)
    selection_mask.scatter_(-1, safe_indices.long(), True)
    return selection_mask[..., :kv_length].contiguous()


def repeat_kv(hidden_states: Tensor, num_repeats: int) -> Tensor:
    """Expand KV heads `(batch, num_kv_heads, seq_len, head_dim)` to match query heads."""
    if num_repeats == 1:
        return hidden_states
    batch_size, num_kv_heads, seq_len, head_dim = hidden_states.shape
    expanded = hidden_states[:, :, None, :, :].expand(batch_size, num_kv_heads, num_repeats, seq_len, head_dim)
    return expanded.reshape(batch_size, num_kv_heads * num_repeats, seq_len, head_dim)


def _merge_compressed_keys(
    previous_compressed: Tensor | None,
    candidate_compressed: Tensor,
    compression_mask: Tensor,
    *,
    query_length: int,
    group_size: int,
) -> Tensor:
    """Insert newly computed block keys after previously completed groups without overwriting finished blocks."""
    if previous_compressed is None:
        return candidate_compressed.contiguous()

    past_groups = compression_mask[:, -(query_length + 1) : -query_length] // group_size
    group_offsets = torch.arange(candidate_compressed.shape[1], device=candidate_compressed.device)
    group_indices = past_groups + group_offsets

    required_capacity = max(previous_compressed.shape[1], int(group_indices.max().item()) + 1)
    if required_capacity > previous_compressed.shape[1]:
        merged = F.pad(previous_compressed, (0, 0, 0, required_capacity - previous_compressed.shape[1]))
    else:
        merged = previous_compressed.clone()

    batch_indices = torch.arange(candidate_compressed.shape[0], device=candidate_compressed.device)[:, None]
    merged[batch_indices, group_indices] = candidate_compressed
    return merged


class Qwen4QSAIndexer(nn.Module):
    """Lightweight block-compression indexer selecting sparse KV indices per query."""

    def __init__(self, config: Qwen4Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.index_n_heads = config.indexer_n_heads
        self.index_kv_heads = config.indexer_kv_heads
        self.index_head_dim = config.indexer_head_dim
        self.token_budget = config.indexer_budget
        self.compress_ratio = config.indexer_compress_ratio

        self.index_qk_proj = nn.Linear(
            config.hidden_size,
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
        )
        self.q_layernorm = Qwen4RMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = Qwen4RMSNorm(self.index_head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        compression_mask: Tensor,
        *,
        previous_compressed_keys: Tensor | None = None,
        previous_tail: Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute selected physical KV indices and updated compressed indexer state."""
        batch_size, seq_length, _ = hidden_states.shape
        cos, sin = position_embeddings
        rope_dim = cos.shape[-1]

        qk = self.index_qk_proj(hidden_states)
        q_raw, k_raw = torch.split(
            qk,
            [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim],
            dim=-1,
        )

        q = self.q_layernorm(q_raw.reshape(batch_size, seq_length, self.index_n_heads, self.index_head_dim))
        q = apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
        k = k_raw.reshape(batch_size, seq_length, self.index_head_dim)

        # Pack raw indexer keys together with RoPE cos/sin so each compressed block keeps its group-start position.
        states = torch.cat((k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)
        groups, next_tail = prepare_compression_groups(
            states,
            compression_mask,
            group_size=self.compress_ratio,
            tail=previous_tail,
        )

        group_keys, cos_groups, sin_groups = groups.split([self.index_head_dim, rope_dim, rope_dim], dim=-1)
        compressed_k = self.k_layernorm(group_keys.float().mean(dim=2).to(k.dtype))
        compressed_k = apply_rotary_pos_emb(
            compressed_k.unsqueeze(2),
            cos=cos_groups[:, :, 0],
            sin=sin_groups[:, :, 0],
            unsqueeze_dim=2,
        ).squeeze(2)

        all_compressed_k = _merge_compressed_keys(
            previous_compressed_keys,
            compressed_k,
            compression_mask,
            query_length=seq_length,
            group_size=self.compress_ratio,
        )

        scores = torch.matmul(q.float(), all_compressed_k.transpose(-1, -2).float().unsqueeze(1))
        scores = scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)

        topk_indices = select_compression_indices(
            scores,
            compression_mask,
            budget=self.token_budget,
            group_size=self.compress_ratio,
            deterministic=deterministic,
        )
        return topk_indices, all_compressed_k, next_tail


class Qwen4SparseAttention(nn.Module):
    """Qwen4-35B-A3B full_attention block: GQA + QK-norm + partial RoPE + QSA indexer + output gate."""

    def __init__(self, config: Qwen4Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = config.num_key_value_groups
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.output_gate_type = config.output_gate_type

        self.q_proj = nn.Linear(self.hidden_size, self.num_attention_heads * self.head_dim * 2, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_attention_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)

        self.q_norm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.indexer = Qwen4QSAIndexer(config, layer_idx)

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        *,
        attention_mask: Tensor | None = None,
        state: QSACacheState | None = None,
        return_state: bool = False,
        deterministic_indexer: bool = False,
    ) -> tuple[Tensor, QSACacheState | None]:
        batch_size, seq_len, _ = hidden_states.shape

        q_and_gate = self.q_proj(hidden_states).reshape(batch_size, seq_len, self.num_attention_heads, self.head_dim * 2)
        query_states, output_gate = torch.chunk(q_and_gate, 2, dim=-1)
        output_gate = output_gate.reshape(batch_size, seq_len, self.num_attention_heads * self.head_dim)

        query_states = self.q_norm(query_states).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).reshape(batch_size, seq_len, self.num_key_value_heads, self.head_dim)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).reshape(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos=cos, sin=sin)

        if state is not None:
            key_states = torch.cat((state.key_states, key_states), dim=2)
            value_states = torch.cat((state.value_states, value_states), dim=2)

        compression_mask = build_compression_mask(
            batch_size,
            seq_len,
            device=hidden_states.device,
            attention_mask=attention_mask,
            past_compression_mask=state.compression_mask if state is not None else None,
        )

        topk_indices, compressed_keys, compression_tail = self.indexer(
            hidden_states,
            position_embeddings,
            compression_mask,
            previous_compressed_keys=state.compressed_keys if state is not None else None,
            previous_tail=state.compression_tail if state is not None else None,
            deterministic=deterministic_indexer,
        )

        kv_length = key_states.shape[2]
        selection_mask = build_selection_mask(topk_indices, kv_length).unsqueeze(1)
        has_valid_key = selection_mask.any(dim=-1, keepdim=True)

        repeated_keys = repeat_kv(key_states, self.num_key_value_groups)
        repeated_values = repeat_kv(value_states, self.num_key_value_groups)

        attn_scores = torch.matmul(query_states, repeated_keys.transpose(-1, -2)) * self.scaling
        attn_scores = attn_scores.masked_fill(~selection_mask, float("-inf"))

        # Guard all-masked padding rows so softmax cannot produce NaNs during training.
        safe_scores = torch.where(has_valid_key, attn_scores, torch.zeros_like(attn_scores))
        attn_weights = F.softmax(safe_scores, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = torch.where(has_valid_key, attn_weights, torch.zeros_like(attn_weights))
        if self.training and self.attention_dropout > 0.0:
            attn_weights = F.dropout(attn_weights, p=self.attention_dropout, training=True)

        attn_output = torch.matmul(attn_weights, repeated_values).transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(batch_size, seq_len, self.num_attention_heads * self.head_dim)
        gate_multiplier = torch.sigmoid(output_gate) if self.output_gate_type == "sigmoid" else F.silu(output_gate)
        output = self.o_proj(attn_output * gate_multiplier)

        next_state: QSACacheState | None = None
        if return_state or state is not None:
            next_state = QSACacheState(
                key_states=key_states.detach(),
                value_states=value_states.detach(),
                compressed_keys=compressed_keys.detach(),
                compression_tail=compression_tail.detach(),
                compression_mask=compression_mask.detach(),
            )
        return output, next_state
