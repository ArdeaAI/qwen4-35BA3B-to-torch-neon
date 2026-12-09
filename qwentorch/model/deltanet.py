"""Gated DeltaNet linear attention layer for Qwen4-35B-A3B.

Implements both the chunkwise parallel UT-transform formulation (for fast training
and prompt prefill) and the token-by-token recurrent update (for O(1)-memory decoding),
along with causal depthwise 1D convolution and gated RMSNorm output projection.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from qwentorch.config import Qwen4Config
from qwentorch.model.norms import Qwen4RMSNormGated


@dataclass(frozen=True)
class DeltaNetState:
    """Fixed-size recurrent and convolution cache state for a Gated DeltaNet layer."""

    conv_state: Tensor
    recurrent_state: Tensor


def l2norm(x: Tensor, dim: int = -1, eps: float = 1e-6) -> Tensor:
    """L2-normalize along `dim` using FLA/Qwen4's `rsqrt(sum(x^2) + eps)` formula."""
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def apply_mask_to_padding_states(hidden_states: Tensor, attention_mask: Tensor | None) -> Tensor:
    """Zero out padded token positions so padding cannot pollute conv or recurrent states."""
    if attention_mask is None:
        return hidden_states
    if attention_mask.ndim != 2 or attention_mask.shape != hidden_states.shape[:2]:
        raise ValueError(f"attention_mask shape {tuple(attention_mask.shape)} must match (batch, seq_len) {tuple(hidden_states.shape[:2])}.")
    return (hidden_states * attention_mask.unsqueeze(-1)).to(hidden_states.dtype)


def causal_depthwise_conv1d(
    conv1d: nn.Conv1d,
    hidden_states: Tensor,
    *,
    conv_state: Tensor | None = None,
    apply_silu: bool = True,
) -> tuple[Tensor, Tensor]:
    """Run causal depthwise 1D convolution with exact prefix state continuity.

    Args:
        conv1d: Depthwise `nn.Conv1d` with `groups == in_channels`.
        hidden_states: Input tensor of shape `(batch, channels, seq_len)`.
        conv_state: Optional trailing `(kernel_size - 1)` pre-activation inputs from prior steps.
        apply_silu: Whether to apply SiLU activation after convolution.

    Returns:
        `(output, next_conv_state)` where `output` has shape `(batch, channels, seq_len)`
        and `next_conv_state` has shape `(batch, channels, kernel_size - 1)`.
    """
    kernel_size = conv1d.kernel_size[0]
    history_len = kernel_size - 1
    input_dtype = hidden_states.dtype
    hidden_cast = hidden_states.to(conv1d.weight.dtype)

    if history_len == 0:
        padded = hidden_cast
        next_conv_state = hidden_cast.new_empty(hidden_cast.shape[0], hidden_cast.shape[1], 0)
    else:
        if conv_state is None:
            padded = F.pad(hidden_cast, (history_len, 0))
        else:
            if conv_state.shape != (hidden_cast.shape[0], hidden_cast.shape[1], history_len):
                raise ValueError(f"conv_state shape {tuple(conv_state.shape)} must match {(hidden_cast.shape[0], hidden_cast.shape[1], history_len)}.")
            padded = torch.cat((conv_state.to(conv1d.weight.dtype), hidden_cast), dim=-1)
        next_conv_state = padded[:, :, -history_len:].detach()

    out = F.conv1d(padded, conv1d.weight, conv1d.bias, padding=0, groups=conv1d.groups)
    if apply_silu:
        out = F.silu(out)
    return out.to(input_dtype), next_conv_state.to(input_dtype)


def chunk_gated_delta_rule(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    decay: Tensor,
    beta: Tensor,
    *,
    chunk_size: int = 64,
    initial_state: Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm: bool = True,
) -> tuple[Tensor, Tensor | None]:
    """Chunkwise parallel Gated Delta Rule via the UT transform.

    Args:
        query: `(batch, seq_len, num_k_heads, head_k_dim)`
        key: `(batch, seq_len, num_k_heads, head_k_dim)`
        value: `(batch, seq_len, num_v_heads, head_v_dim)`
        decay: Log-space decay `g <= 0` of shape `(batch, seq_len, num_v_heads)`
        beta: Delta-rule write rate in `(0, 1)` of shape `(batch, seq_len, num_v_heads)`
        chunk_size: Sequence block size for intra-chunk parallel matmuls.
        initial_state: Optional prior recurrent state `(batch, num_v_heads, head_k_dim, head_v_dim)`.
        output_final_state: Whether to return the final fp32 recurrent state.
        use_qk_l2norm: Whether to L2-normalize queries and keys in fp32.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    initial_dtype = query.dtype
    batch_size, seq_len, num_k_heads, head_k_dim = key.shape
    num_v_heads, head_v_dim = value.shape[-2:]

    if num_k_heads != num_v_heads:
        repeat_factor = num_v_heads // num_k_heads
        query = query.repeat_interleave(repeat_factor, dim=2)
        key = key.repeat_interleave(repeat_factor, dim=2)

    query_fp32 = query.transpose(1, 2).to(torch.float32).contiguous()
    key_fp32 = key.transpose(1, 2).to(torch.float32).contiguous()
    value_fp32 = value.transpose(1, 2).to(torch.float32).contiguous()
    beta_fp32 = beta.transpose(1, 2).to(torch.float32).contiguous()
    decay_fp32 = decay.transpose(1, 2).to(torch.float32).contiguous()

    if use_qk_l2norm:
        query_fp32 = l2norm(query_fp32, dim=-1, eps=1e-6)
        key_fp32 = l2norm(key_fp32, dim=-1, eps=1e-6)

    query_fp32 = query_fp32 * (head_k_dim**-0.5)

    pad_size = (chunk_size - seq_len % chunk_size) % chunk_size
    if pad_size > 0:
        query_fp32 = F.pad(query_fp32, (0, 0, 0, pad_size))
        key_fp32 = F.pad(key_fp32, (0, 0, 0, pad_size))
        value_fp32 = F.pad(value_fp32, (0, 0, 0, pad_size))
        beta_fp32 = F.pad(beta_fp32, (0, pad_size))
        decay_fp32 = F.pad(decay_fp32, (0, pad_size))

    total_len = seq_len + pad_size
    num_chunks = total_len // chunk_size

    v_beta = value_fp32 * beta_fp32.unsqueeze(-1)
    k_beta = key_fp32 * beta_fp32.unsqueeze(-1)

    query_chunks = query_fp32.reshape(batch_size, num_v_heads, num_chunks, chunk_size, head_k_dim)
    key_chunks = key_fp32.reshape(batch_size, num_v_heads, num_chunks, chunk_size, head_k_dim)
    k_beta_chunks = k_beta.reshape(batch_size, num_v_heads, num_chunks, chunk_size, head_k_dim)
    v_beta_chunks = v_beta.reshape(batch_size, num_v_heads, num_chunks, chunk_size, head_v_dim)
    decay_chunks = decay_fp32.reshape(batch_size, num_v_heads, num_chunks, chunk_size)

    strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    cum_decay = decay_chunks.cumsum(dim=-1)

    # Pairwise log-decay (cum_decay[i] - cum_decay[j]) masked to -inf above diagonal before exp to prevent overflow.
    pairwise_decay = (cum_decay.unsqueeze(-1) - cum_decay.unsqueeze(-2)).masked_fill(strictly_upper_mask, float("-inf")).exp()

    ut_system = (k_beta_chunks @ key_chunks.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query_chunks @ key_chunks.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta_chunks * cum_decay.exp().unsqueeze(-1)

    # Solve unit lower-triangular system (I + strictly_lower(ut_system)) X = RHS for UT-transformed updates.
    new_values = torch.linalg.solve_triangular(ut_system, v_beta_chunks, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)

    if initial_state is None:
        recurrent_state = torch.zeros(batch_size, num_v_heads, head_k_dim, head_v_dim, dtype=torch.float32, device=query.device)
    else:
        recurrent_state = initial_state.to(device=query.device, dtype=torch.float32)

    query_decayed = query_chunks * cum_decay.exp().unsqueeze(-1)
    key_decayed = key_chunks * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    chunk_outputs: list[Tensor] = []
    for chunk_idx in range(num_chunks):
        v_new = new_values[:, :, chunk_idx] - k_cumdecay[:, :, chunk_idx] @ recurrent_state
        inter_chunk_attn = query_decayed[:, :, chunk_idx] @ recurrent_state
        chunk_out = inter_chunk_attn + intra_chunk_attn[:, :, chunk_idx] @ v_new
        chunk_outputs.append(chunk_out)
        recurrent_state = recurrent_state * chunk_decay[:, :, chunk_idx] + key_decayed[:, :, chunk_idx].transpose(-1, -2) @ v_new

    output = torch.stack(chunk_outputs, dim=2).reshape(batch_size, num_v_heads, total_len, head_v_dim)
    output = output[:, :, :seq_len].transpose(1, 2).contiguous().to(initial_dtype)
    final_state = recurrent_state if output_final_state else None
    return output, final_state


def recurrent_gated_delta_rule(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    decay: Tensor,
    beta: Tensor,
    *,
    initial_state: Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm: bool = True,
) -> tuple[Tensor, Tensor | None]:
    """Token-by-token Gated Delta Rule for incremental autoregressive decoding."""
    initial_dtype = query.dtype
    batch_size, seq_len, num_k_heads, head_k_dim = key.shape
    num_v_heads, head_v_dim = value.shape[-2:]

    if num_k_heads != num_v_heads:
        repeat_factor = num_v_heads // num_k_heads
        query = query.repeat_interleave(repeat_factor, dim=2)
        key = key.repeat_interleave(repeat_factor, dim=2)

    query_fp32 = query.transpose(1, 2).to(torch.float32).contiguous()
    key_fp32 = key.transpose(1, 2).to(torch.float32).contiguous()
    value_fp32 = value.transpose(1, 2).to(torch.float32).contiguous()
    beta_fp32 = beta.transpose(1, 2).to(torch.float32).contiguous()
    decay_fp32 = decay.transpose(1, 2).to(torch.float32).contiguous()

    if use_qk_l2norm:
        query_fp32 = l2norm(query_fp32, dim=-1, eps=1e-6)
        key_fp32 = l2norm(key_fp32, dim=-1, eps=1e-6)

    query_fp32 = query_fp32 * (head_k_dim**-0.5)

    if initial_state is None:
        recurrent_state = torch.zeros(batch_size, num_v_heads, head_k_dim, head_v_dim, dtype=torch.float32, device=query.device)
    else:
        recurrent_state = initial_state.to(device=query.device, dtype=torch.float32)

    step_outputs: list[Tensor] = []
    for step_idx in range(seq_len):
        q_t = query_fp32[:, :, step_idx]
        k_t = key_fp32[:, :, step_idx]
        v_t = value_fp32[:, :, step_idx]

        decay_t = decay_fp32[:, :, step_idx].exp()[..., None, None]
        recurrent_state = recurrent_state * decay_t

        beta_t = beta_fp32[:, :, step_idx].unsqueeze(-1)
        kv_mem = (recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        recurrent_state = recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)

        out_t = (recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)
        step_outputs.append(out_t)

    output = torch.stack(step_outputs, dim=2).transpose(1, 2).contiguous().to(initial_dtype)
    final_state = recurrent_state if output_final_state else None
    return output, final_state


class Qwen4GatedDeltaNet(nn.Module):
    """Qwen4-35B-A3B linear attention block (layers 1, 2, 3 of each 4-layer macro-block)."""

    def __init__(self, config: Qwen4Config, layer_idx: int, *, chunk_size: int = 64) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.chunk_size = chunk_size
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim

        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )

        # Discretization parameters: A > 0 kept bounded away from 0 so log(A) stays finite.
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        initial_a = torch.empty(self.num_v_heads).uniform_(0.01, 16.0)
        self.A_log = nn.Parameter(torch.log(initial_a))

        self.norm = Qwen4RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps, activation=config.output_gate_type)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: Tensor,
        *,
        attention_mask: Tensor | None = None,
        state: DeltaNetState | None = None,
        return_state: bool = False,
        use_recurrent: bool | None = None,
    ) -> tuple[Tensor, DeltaNetState | None]:
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape

        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        gate_z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)
        write_logits = self.in_proj_b(hidden_states)
        decay_logits = self.in_proj_a(hidden_states)

        conv_state = state.conv_state if state is not None else None
        recurrent_state = state.recurrent_state if state is not None else None
        mixed_qkv, next_conv_state = causal_depthwise_conv1d(self.conv1d, mixed_qkv, conv_state=conv_state, apply_silu=True)
        mixed_qkv = mixed_qkv.transpose(1, 2)

        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)

        beta = torch.sigmoid(write_logits)
        # Keep decay exponentiation in float32 to prevent overflow/underflow in half precision.
        decay = -self.A_log.float().exp() * F.softplus(decay_logits.float() + self.dt_bias.float())

        track_state = return_state or state is not None
        run_recurrent = use_recurrent if use_recurrent is not None else (recurrent_state is not None and seq_len == 1)
        if run_recurrent:
            core_out, next_recurrent_state = recurrent_gated_delta_rule(
                query,
                key,
                value,
                decay,
                beta,
                initial_state=recurrent_state,
                output_final_state=track_state,
                use_qk_l2norm=True,
            )
        else:
            core_out, next_recurrent_state = chunk_gated_delta_rule(
                query,
                key,
                value,
                decay,
                beta,
                chunk_size=self.chunk_size,
                initial_state=recurrent_state,
                output_final_state=track_state,
                use_qk_l2norm=True,
            )

        gated_out = self.norm(core_out.reshape(-1, self.head_v_dim), gate_z.reshape(-1, self.head_v_dim))
        output = self.out_proj(gated_out.reshape(batch_size, seq_len, self.value_dim))

        next_state: DeltaNetState | None = None
        if track_state:
            assert next_recurrent_state is not None
            next_state = DeltaNetState(conv_state=next_conv_state, recurrent_state=next_recurrent_state.detach())
        return output, next_state
