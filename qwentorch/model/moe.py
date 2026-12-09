"""Sparse Mixture-of-Experts (256 routed + 1 gated shared expert) for Qwen4-35B-A3B."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from qwentorch.config import Qwen4Config


class Qwen4MLP(nn.Module):
    """SwiGLU feed-forward block used for Qwen4's always-active shared expert."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class Qwen4TopKRouter(nn.Module):
    """Linear router selecting top-k experts per token with optional probability renormalization."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.norm_topk_prob = config.norm_topk_prob
        self.hidden_size = config.hidden_size
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_size))
        nn.init.normal_(self.weight, mean=0.0, std=config.initializer_range)

    def forward(self, hidden_states: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return `(router_logits, top_k_weights, top_k_indices)` for flattened token states."""
        flat_states = hidden_states.reshape(-1, self.hidden_size)
        router_logits = F.linear(flat_states, self.weight)
        router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        top_k_weights, top_k_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
        return router_logits, top_k_weights.to(router_logits.dtype), top_k_indices


class Qwen4Experts(nn.Module):
    """Batched 3D SwiGLU expert parameter bank with sparse active-expert dispatch."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size

        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_size, self.hidden_size))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, self.intermediate_size))
        nn.init.normal_(self.gate_up_proj, mean=0.0, std=config.initializer_range)
        nn.init.normal_(self.down_proj, mean=0.0, std=config.initializer_range)

    def forward(self, hidden_states: Tensor, top_k_indices: Tensor, top_k_weights: Tensor) -> Tensor:
        final_hidden = torch.zeros_like(hidden_states)
        with torch.no_grad():
            # One-hot mask over experts: shape (num_experts, top_k, num_tokens).
            expert_mask = F.one_hot(top_k_indices, num_classes=self.num_experts).permute(2, 1, 0)
            active_experts = expert_mask.sum(dim=(-1, -2)).nonzero().squeeze(-1)

        for expert_tensor in active_experts:
            expert_idx = int(expert_tensor.item())
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            routed_states = hidden_states[token_idx]
            gate, up = F.linear(routed_states, self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            expert_hidden = F.linear(F.silu(gate) * up, self.down_proj[expert_idx])
            weighted_hidden = expert_hidden * top_k_weights[token_idx, top_k_pos].unsqueeze(-1)
            final_hidden.index_add_(0, token_idx, weighted_hidden.to(final_hidden.dtype))

        return final_hidden


class Qwen4SparseMoeBlock(nn.Module):
    """Sparse MoE FFN combining top-k routed SwiGLU experts with a sigmoid-gated shared expert."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.gate = Qwen4TopKRouter(config)
        self.experts = Qwen4Experts(config)
        self.shared_expert = Qwen4MLP(config.hidden_size, config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states: Tensor) -> tuple[Tensor, Tensor]:
        """Return `(ffn_output, router_logits)` where `router_logits` has shape `(batch * seq_len, num_experts)`."""
        batch_size, seq_len, hidden_size = hidden_states.shape
        flat_states = hidden_states.reshape(-1, hidden_size)

        router_logits, routing_weights, selected_experts = self.gate(flat_states)
        routed_output = self.experts(flat_states, selected_experts, routing_weights)

        shared_output = self.shared_expert(flat_states)
        shared_output = torch.sigmoid(self.shared_expert_gate(flat_states)) * shared_output

        combined = (routed_output + shared_output).reshape(batch_size, seq_len, hidden_size)
        return combined, router_logits


def load_balancing_loss_func(
    router_logits: Sequence[Tensor],
    *,
    num_experts: int,
    top_k: int,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Switch-Transformer auxiliary load-balancing loss across MoE layers.

    Penalizes correlation between routing probability mass and discrete top-k
    assignment counts so experts receive balanced token traffic.
    """
    if not router_logits:
        raise ValueError("router_logits must contain at least one layer's logits.")

    compute_device = router_logits[0].device
    tokens_per_expert_sum = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
    router_prob_sum = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
    total_rows = torch.zeros((), dtype=torch.float32, device=compute_device)

    flat_mask: Tensor | None = None
    if attention_mask is not None:
        flat_mask = attention_mask.reshape(-1).to(device=compute_device, dtype=torch.float32)

    for layer_logits in router_logits:
        probs = F.softmax(layer_logits.to(device=compute_device, dtype=torch.float32), dim=-1)
        _, selected_experts = torch.topk(probs, top_k, dim=-1)
        flat_selected = selected_experts.reshape(-1)

        if flat_mask is None:
            ones = torch.ones_like(flat_selected, dtype=torch.float32)
            tokens_per_expert_sum = tokens_per_expert_sum + torch.zeros_like(tokens_per_expert_sum).scatter_add_(0, flat_selected, ones)
            router_prob_sum = router_prob_sum + probs.sum(dim=0)
            total_rows = total_rows + float(probs.shape[0])
        else:
            if flat_mask.shape[0] != probs.shape[0]:
                raise ValueError(f"Flattened attention_mask length ({flat_mask.shape[0]}) must match router tokens ({probs.shape[0]}).")
            token_weights = flat_mask.repeat_interleave(top_k)
            tokens_per_expert_sum = tokens_per_expert_sum + torch.zeros_like(tokens_per_expert_sum).scatter_add_(0, flat_selected, token_weights)
            router_prob_sum = router_prob_sum + (probs * flat_mask.unsqueeze(-1)).sum(dim=0)
            total_rows = total_rows + flat_mask.sum()

    denom = total_rows.clamp_min(1.0)
    tokens_per_expert = tokens_per_expert_sum / denom
    router_prob_per_expert = router_prob_sum / denom
    return torch.sum(tokens_per_expert * router_prob_per_expert) * float(num_experts)


def compute_expert_utilization(
    router_logits: Sequence[Tensor],
    *,
    num_experts: int,
    top_k: int,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Compute normalized per-expert assignment share summing to 1.0 (for telemetry plots)."""
    if not router_logits:
        raise ValueError("router_logits must contain at least one layer's logits.")

    compute_device = router_logits[0].device
    counts = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
    flat_mask = attention_mask.reshape(-1).to(device=compute_device, dtype=torch.float32) if attention_mask is not None else None

    with torch.no_grad():
        for layer_logits in router_logits:
            _, selected = torch.topk(layer_logits.to(compute_device), top_k, dim=-1)
            flat_selected = selected.reshape(-1)
            weights = torch.ones_like(flat_selected, dtype=torch.float32) if flat_mask is None else flat_mask.repeat_interleave(top_k)
            counts.scatter_add_(0, flat_selected, weights)

    total = counts.sum().clamp_min(1.0)
    return counts / total
