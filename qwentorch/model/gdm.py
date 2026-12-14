"""Closed-Form Gradient-Delta Memory (GDM) for zero-backprop test-time adaptation.

Computes the exact analytical cross-entropy descent direction with respect to the
pre-logit hidden state (`w_{x_t} - E_{p_{t-1}}[w]`) and realized surprisal strictly
causally from past tokens, then stores those corrections in a fixed-size fast-weight
matrix updated by Qwen4's Gated Delta Rule.

Also provides parameter-matched control modes (`gradient_additive` for a modernized
Clark et al. 2022 additive Fast Weight Layer, and `token_delta` for raw unembedding
association without prediction-error subtraction) so experiments isolate both the
cross-entropy gradient signal and the delta-rule self-damping mechanism.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from qwentorch.config import GDMMode, Qwen4Config
from qwentorch.model.deltanet import (
    apply_mask_to_padding_states,
    chunk_gated_delta_rule,
    l2norm,
    recurrent_gated_delta_rule,
)
from qwentorch.model.norms import Qwen4RMSNorm, Qwen4RMSNormGated

_MIN_GDM_DECAY_RATE = 0.002
_MAX_GDM_DECAY_RATE = 0.5
_SINGLE_HEAD_DECAY_RATE = 0.05


@dataclass(frozen=True)
class GDMState:
    """Fixed-size O(1) incremental decoding state for Gradient-Delta Memory."""

    recurrent_state: Tensor
    prev_hidden: Tensor
    prev_expected_w: Tensor
    prev_logsumexp: Tensor
    prev_valid: Tensor


def build_initial_gdm_a_log(num_v_heads: int, *, device: torch.device | None = None) -> Tensor:
    """Build deterministic geometrically spaced log-decay rates spanning fast to document timescales."""
    if num_v_heads <= 0:
        raise ValueError(f"num_v_heads must be positive, got {num_v_heads}.")
    if num_v_heads == 1:
        return torch.tensor([math.log(_SINGLE_HEAD_DECAY_RATE)], dtype=torch.float32, device=device)
    return torch.linspace(math.log(_MIN_GDM_DECAY_RATE), math.log(_MAX_GDM_DECAY_RATE), num_v_heads, dtype=torch.float32, device=device)


def chunk_additive_linear_rule(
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
    """Chunkwise parallel decayed additive fast-weight rule (no delta erasure).

    Matches `chunk_gated_delta_rule`'s exact interface, fp32 accumulation, QK L2 norm,
    and scaling, differing strictly by replacing `(v_t - M_{t-1}^T k_t)` with `v_t`:
    `M_t = exp(decay_t) * M_{t-1} + beta_t * k_t @ v_t^T`.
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
    query_chunks = query_fp32.reshape(batch_size, num_v_heads, num_chunks, chunk_size, head_k_dim)
    key_chunks = key_fp32.reshape(batch_size, num_v_heads, num_chunks, chunk_size, head_k_dim)
    v_beta_chunks = v_beta.reshape(batch_size, num_v_heads, num_chunks, chunk_size, head_v_dim)
    decay_chunks = decay_fp32.reshape(batch_size, num_v_heads, num_chunks, chunk_size)

    strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    cum_decay = decay_chunks.cumsum(dim=-1)
    pairwise_decay = (cum_decay.unsqueeze(-1) - cum_decay.unsqueeze(-2)).masked_fill(strictly_upper_mask, float("-inf")).exp()
    intra_chunk_attn = (query_chunks @ key_chunks.transpose(-1, -2)) * pairwise_decay

    if initial_state is None:
        recurrent_state = torch.zeros(batch_size, num_v_heads, head_k_dim, head_v_dim, dtype=torch.float32, device=query.device)
    else:
        recurrent_state = initial_state.to(device=query.device, dtype=torch.float32)

    query_decayed = query_chunks * cum_decay.exp().unsqueeze(-1)
    key_decayed = key_chunks * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    chunk_outputs: list[Tensor] = []
    for chunk_idx in range(num_chunks):
        v_weighted = v_beta_chunks[:, :, chunk_idx]
        inter_chunk_attn = query_decayed[:, :, chunk_idx] @ recurrent_state
        chunk_out = inter_chunk_attn + intra_chunk_attn[:, :, chunk_idx] @ v_weighted
        chunk_outputs.append(chunk_out)
        recurrent_state = recurrent_state * chunk_decay[:, :, chunk_idx] + key_decayed[:, :, chunk_idx].transpose(-1, -2) @ v_weighted

    output = torch.stack(chunk_outputs, dim=2).reshape(batch_size, num_v_heads, total_len, head_v_dim)
    output = output[:, :, :seq_len].transpose(1, 2).contiguous().to(initial_dtype)
    final_state = recurrent_state if output_final_state else None
    return output, final_state


def recurrent_additive_linear_rule(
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
    """Token-by-token decayed additive fast-weight recurrence matching `chunk_additive_linear_rule`."""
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
        update = v_t * beta_t
        recurrent_state = recurrent_state + k_t.unsqueeze(-1) * update.unsqueeze(-2)

        out_t = (recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)
        step_outputs.append(out_t)

    output = torch.stack(step_outputs, dim=2).transpose(1, 2).contiguous().to(initial_dtype)
    final_state = recurrent_state if output_final_state else None
    return output, final_state


def compute_expected_unembedding(
    base_logits: Tensor,
    lm_head_weight: Tensor,
    *,
    top_k: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Return `(expected_w, logsumexp)` in float32 using detached base logits and unembedding weights."""
    logits_fp32 = base_logits.detach().float()
    weight_fp32 = lm_head_weight.detach().float()
    logsumexp = torch.logsumexp(logits_fp32, dim=-1)

    if top_k is not None and top_k < logits_fp32.shape[-1]:
        top_vals, top_indices = torch.topk(logits_fp32, k=top_k, dim=-1)
        top_probs = torch.softmax(top_vals, dim=-1)
        gathered_w = F.embedding(top_indices, weight_fp32)
        expected_w = (top_probs.unsqueeze(-1) * gathered_w).sum(dim=-2)
    else:
        probs = torch.softmax(logits_fp32, dim=-1)
        expected_w = torch.matmul(probs, weight_fp32)
    return expected_w, logsumexp


class GradientDeltaMemory(nn.Module):
    """Analytically supervised fast-weight adaptation head operating before `lm_head`.

    For each valid causal transition `(t - 1 -> t)`, computes the realized base-model
    cross-entropy descent direction `w_{x_t} - E_{p_{t-1}}[w]` and scalar surprisal
    `-log p_{t-1}(x_t)` with zero backpropagation, updates a fixed-size matrix memory
    keyed by `h_{t-1}`, and queries it with `h_t` to produce a zero-initialized residual
    correction `delta_h`.
    """

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        if config.gdm_mode == "none":
            raise ValueError("GradientDeltaMemory requires config.gdm_mode != 'none'.")

        self.mode: GDMMode = config.gdm_mode
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.effective_gdm_num_key_heads
        self.num_v_heads = config.effective_gdm_num_value_heads
        self.head_k_dim = config.effective_gdm_key_head_dim
        self.head_v_dim = config.effective_gdm_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.chunk_size = config.gdm_chunk_size
        self.top_k_expectation = config.gdm_top_k_expectation

        self.query_norm = Qwen4RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.key_norm = Qwen4RMSNorm(self.hidden_size, eps=config.rms_norm_eps)

        self.q_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.z_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.a_proj = nn.Linear(self.hidden_size + 1, self.num_v_heads, bias=False)
        self.b_proj = nn.Linear(self.hidden_size + 1, self.num_v_heads, bias=False)

        self.dt_bias = nn.Parameter(torch.zeros(self.num_v_heads))
        self.A_log = nn.Parameter(build_initial_gdm_a_log(self.num_v_heads))

        self.norm = Qwen4RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps, activation=config.output_gate_type)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.reset_special_parameters()

    def reset_special_parameters(self) -> None:
        """Restore identity residual initialization and deterministic multi-timescale decays."""
        nn.init.zeros_(self.dt_bias)
        with torch.no_grad():
            self.A_log.copy_(build_initial_gdm_a_log(self.num_v_heads, device=self.A_log.device))
        nn.init.zeros_(self.out_proj.weight)

    def _validate_state(self, state: GDMState, batch_size: int) -> None:
        expected_rec = (batch_size, self.num_v_heads, self.head_k_dim, self.head_v_dim)
        expected_h = (batch_size, 1, self.hidden_size)
        expected_scalar = (batch_size, 1)
        if state.recurrent_state.shape != expected_rec:
            raise ValueError(f"GDM recurrent_state shape {tuple(state.recurrent_state.shape)} must match {expected_rec}.")
        if state.prev_hidden.shape != expected_h:
            raise ValueError(f"GDM prev_hidden shape {tuple(state.prev_hidden.shape)} must match {expected_h}.")
        if state.prev_expected_w.shape != expected_h:
            raise ValueError(f"GDM prev_expected_w shape {tuple(state.prev_expected_w.shape)} must match {expected_h}.")
        if state.prev_logsumexp.shape != expected_scalar:
            raise ValueError(f"GDM prev_logsumexp shape {tuple(state.prev_logsumexp.shape)} must match {expected_scalar}.")
        if state.prev_valid.shape != expected_scalar:
            raise ValueError(f"GDM prev_valid shape {tuple(state.prev_valid.shape)} must match {expected_scalar}.")

    def forward(
        self,
        hidden_states: Tensor,
        input_ids: Tensor,
        base_logits: Tensor,
        lm_head_weight: Tensor,
        *,
        attention_mask: Tensor | None = None,
        state: GDMState | None = None,
        return_state: bool = False,
        use_recurrent: bool | None = None,
    ) -> tuple[Tensor, GDMState | None]:
        """Compute residual hidden correction `delta_h` and optional updated `GDMState`."""
        batch_size, seq_len, hidden_dim = hidden_states.shape
        if hidden_dim != self.hidden_size:
            raise ValueError(f"Expected hidden_size {self.hidden_size}, got {hidden_dim}.")
        if input_ids.shape != (batch_size, seq_len):
            raise ValueError(f"input_ids shape {tuple(input_ids.shape)} must match {(batch_size, seq_len)}.")

        device = hidden_states.device
        dtype = hidden_states.dtype

        if attention_mask is not None:
            if attention_mask.ndim != 2 or attention_mask.shape[0] != batch_size or attention_mask.shape[1] < seq_len:
                raise ValueError(f"attention_mask shape {tuple(attention_mask.shape)} is incompatible with ({batch_size}, {seq_len}).")
            step_mask = attention_mask[:, -seq_len:].to(device=device).bool()
        else:
            step_mask = torch.ones((batch_size, seq_len), device=device, dtype=torch.bool)

        expected_w, logsumexp = compute_expected_unembedding(
            base_logits,
            lm_head_weight,
            top_k=self.top_k_expectation,
        )

        if state is None:
            init_h = hidden_states.new_zeros((batch_size, 1, self.hidden_size))
            init_expected_w = torch.zeros((batch_size, 1, self.hidden_size), device=device, dtype=torch.float32)
            init_logsumexp = torch.zeros((batch_size, 1), device=device, dtype=torch.float32)
            init_valid = torch.zeros((batch_size, 1), device=device, dtype=torch.bool)
            recurrent_state: Tensor | None = None
        else:
            self._validate_state(state, batch_size)
            init_h = state.prev_hidden.to(device=device, dtype=dtype)
            init_expected_w = state.prev_expected_w.to(device=device, dtype=torch.float32)
            init_logsumexp = state.prev_logsumexp.to(device=device, dtype=torch.float32)
            init_valid = state.prev_valid.to(device=device, dtype=torch.bool)
            recurrent_state = state.recurrent_state

        prev_h = torch.cat((init_h, hidden_states[:, :-1]), dim=1)
        prev_expected_w = torch.cat((init_expected_w, expected_w[:, :-1]), dim=1)
        prev_logsumexp = torch.cat((init_logsumexp, logsumexp[:, :-1]), dim=1)
        prev_valid = torch.cat((init_valid, step_mask[:, :-1]), dim=1)
        valid_update = prev_valid & step_mask

        weight_fp32 = lm_head_weight.detach().float()
        # Global scalar RMS preserves exact zero when p(x_t) == 1 while normalizing scale to O(1).
        w_rms = torch.sqrt(weight_fp32.pow(2).mean().clamp_min(1e-12))
        w_actual = F.embedding(input_ids.long(), weight_fp32)

        if self.mode in ("gradient_delta", "gradient_additive"):
            raw_value_fp32 = (w_actual - prev_expected_w) / w_rms
            target_logit = (prev_h.detach().float() * w_actual).sum(dim=-1)
            surprisal = (prev_logsumexp - target_logit).clamp_min(0.0)
            surprisal_feat_fp32 = torch.log1p(surprisal).unsqueeze(-1)
        else:
            # Parameter-matched `token_delta` control: writes raw unembedding with zero surprisal feature.
            raw_value_fp32 = w_actual / w_rms
            surprisal_feat_fp32 = torch.zeros((batch_size, seq_len, 1), device=device, dtype=torch.float32)

        valid_mask_f = valid_update.unsqueeze(-1).to(dtype=dtype)
        raw_value = raw_value_fp32.to(dtype=dtype) * valid_mask_f
        surprisal_feat = surprisal_feat_fp32.to(dtype=dtype) * valid_mask_f

        normed_prev_h = self.key_norm(prev_h * valid_mask_f) * valid_mask_f
        masked_curr_h = apply_mask_to_padding_states(hidden_states, step_mask.to(dtype=dtype))
        normed_curr_h = self.query_norm(masked_curr_h) * step_mask.unsqueeze(-1).to(dtype=dtype)

        query = self.q_proj(normed_curr_h).reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        key = self.k_proj(normed_prev_h).reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        value = self.v_proj(raw_value).reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)
        gate_z = self.z_proj(normed_curr_h).reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)

        gate_input = torch.cat((normed_prev_h, surprisal_feat), dim=-1)
        beta = torch.sigmoid(self.b_proj(gate_input)) * valid_mask_f
        decay = -self.A_log.float().exp() * F.softplus(self.a_proj(gate_input).float() + self.dt_bias.float())
        decay = decay * valid_update.unsqueeze(-1).float()

        track_state = return_state or state is not None
        run_recurrent = use_recurrent if use_recurrent is not None else (recurrent_state is not None and seq_len == 1)

        if self.mode == "gradient_additive":
            if run_recurrent:
                core_out, next_recurrent_state = recurrent_additive_linear_rule(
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
                core_out, next_recurrent_state = chunk_additive_linear_rule(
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
        else:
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
        delta_h = self.out_proj(gated_out.reshape(batch_size, seq_len, self.value_dim))
        delta_h = delta_h * step_mask.unsqueeze(-1).to(dtype=dtype)

        next_state: GDMState | None = None
        if track_state:
            assert next_recurrent_state is not None
            next_state = GDMState(
                recurrent_state=next_recurrent_state.detach(),
                prev_hidden=hidden_states[:, -1:].detach(),
                prev_expected_w=expected_w[:, -1:].detach(),
                prev_logsumexp=logsumexp[:, -1:].detach(),
                prev_valid=step_mask[:, -1:].detach(),
            )
        return delta_h, next_state
