"""Per-Layer N-gram Embedding (PLE) with SplitMix64 prime hashing and dilated conv."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from qwentorch.config import Qwen4Config
from qwentorch.model.deltanet import apply_mask_to_padding_states
from qwentorch.model.norms import Qwen4RMSNorm

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


@dataclass(frozen=True)
class PLELayerState:
    """Incremental decoding state for a PLE module (token history + dilated conv history)."""

    token_context: Tensor
    conv_state: Tensor


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def build_ple_layer_multipliers(unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int) -> Tensor:
    """Deterministically derive odd 64-bit hash multipliers for each token offset in an n-gram."""
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return torch.tensor(multipliers, dtype=torch.long)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def find_nth_prime_after(start: int, count: int) -> int:
    """Return the `count`-th prime strictly greater than `start`."""
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


class Qwen4NGramEmbedding(nn.Module):
    """Multi-head prime-hashed n-gram embedding table for n = 2..ngram_size."""

    layer_multipliers: Tensor
    ngram_heads_vocab_sizes: Tensor
    ngram_heads_offsets: Tensor

    def __init__(self, config: Qwen4Config, *, layer_idx: int, ple_layer_index: int = 0) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.ple_layer_index = ple_layer_index
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = config.ple_ngram_heads
        self.head_dim_per_ngram = config.ple_head_dim
        self.unigram_vocab_size = config.vocab_size
        self.ngram_vocab_size_base = config.ngram_vocab_size_base
        self.seed = config.ple_seed
        self.eos_token_id = config.eos_token_id

        head_vocab_sizes: list[int] = []
        head_offsets: list[int] = []
        total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = find_nth_prime_after(self.ngram_vocab_size_base - 1, global_head_idx + 1)
            head_vocab_sizes.append(size)
            head_offsets.append(total_vocab_size)
            total_vocab_size += size

        self.head_vocab_sizes = tuple(head_vocab_sizes)
        self.head_offsets = tuple(head_offsets)
        self.total_vocab_size = total_vocab_size

        self.register_buffer(
            "layer_multipliers",
            build_ple_layer_multipliers(self.unigram_vocab_size, self.ngram_size, self.ple_layer_index, self.seed),
            persistent=True,
        )
        self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(head_vocab_sizes, dtype=torch.long), persistent=True)
        self.register_buffer("ngram_heads_offsets", torch.tensor(head_offsets, dtype=torch.long), persistent=True)

        divisor = config.make_ngram_vocab_size_divisible_by
        self.padded_vocab_size = math.ceil(self.total_vocab_size / divisor) * divisor
        self.ngram_embedding = nn.Embedding(self.padded_vocab_size, self.head_dim_per_ngram)

    def _shift_right_ignore_eos(self, token_ids: Tensor, shift: int) -> Tensor:
        if shift == 0:
            return token_ids
        batch_size, seq_len = token_ids.shape
        positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
        eos_positions = torch.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat((eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]), dim=1)
        segment_start = previous_eos + 1

        position_in_segment = positions.unsqueeze(0) - segment_start
        source_positions = positions - shift
        gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
        shifted = token_ids.gather(dim=1, index=gather_positions)
        valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    def forward(
        self,
        input_ids: Tensor,
        *,
        token_context: Tensor | None = None,
        return_state: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        ids = input_ids.long()
        batch_size, seq_len = ids.shape

        if token_context is None:
            previous_context = ids.new_full((batch_size, self.context_len), self.eos_token_id)
        else:
            if token_context.shape != (batch_size, self.context_len):
                raise ValueError(f"token_context shape {tuple(token_context.shape)} must match {(batch_size, self.context_len)}.")
            previous_context = token_context.to(device=ids.device, dtype=torch.long)

        token_history = torch.cat((previous_context, ids), dim=-1)
        next_token_context = token_history[:, -self.context_len :].detach() if (return_state or token_context is not None) else None

        shifted_tokens = [self._shift_right_ignore_eos(token_history, shift) for shift in range(self.ngram_size)]

        blocks: list[Tensor] = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed_ids = shifted_tokens[0] * self.layer_multipliers[0]
            for pos in range(1, ngram):
                mixed_ids = torch.bitwise_xor(mixed_ids, shifted_tokens[pos] * self.layer_multipliers[pos])
            head_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            head_offsets = self.ngram_heads_offsets[start_idx:end_idx]
            hashed = torch.remainder(mixed_ids.unsqueeze(-1), head_sizes.view(1, 1, -1))
            blocks.append(hashed + head_offsets.view(1, 1, -1))

        ngram_ids = torch.cat(blocks, dim=-1)[:, -seq_len:]
        embedded = self.ngram_embedding(ngram_ids).flatten(-2)
        return embedded, next_token_context


class Qwen4PLELayer(nn.Module):
    """Per-Layer Embedding injection module gating hashed n-grams into hyper-connection streams."""

    def __init__(self, config: Qwen4Config, *, layer_idx: int, ple_layer_index: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.hyper_hidden_size = config.hyper_hidden_size
        self.ple_embed_dim = config.ple_embed_dim

        self.ple_embedding = Qwen4NGramEmbedding(config, layer_idx=layer_idx, ple_layer_index=ple_layer_index)
        self.conv_kernel_size = config.ple_conv_kernel_size
        self.conv_dilation = config.ngram_size
        self.conv_history_len = (self.conv_kernel_size - 1) * self.conv_dilation

        self.key_proj = nn.Linear(self.ple_embed_dim, self.hyper_hidden_size, bias=False)
        self.value_proj = nn.Linear(self.ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = Qwen4RMSNorm(self.hyper_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_query = Qwen4RMSNorm(self.hyper_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_conv = Qwen4RMSNorm(self.hyper_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            self.hyper_hidden_size,
            self.hyper_hidden_size,
            kernel_size=self.conv_kernel_size,
            groups=self.hyper_hidden_size,
            dilation=self.conv_dilation,
            bias=False,
        )
        # Zero-init matches upstream Qwen4 so the dilated conv starts as an identity residual branch.
        nn.init.zeros_(self.conv1d.weight)

    def _dilated_causal_conv(self, hidden_states: Tensor, *, conv_state: Tensor | None, track_state: bool) -> tuple[Tensor, Tensor | None]:
        input_dtype = hidden_states.dtype
        x = hidden_states.transpose(1, 2).to(self.conv1d.weight.dtype)
        batch_size, channels, _ = x.shape

        if self.conv_history_len == 0:
            padded = x
            next_conv_state = x.new_empty(batch_size, channels, 0) if track_state else None
        else:
            if conv_state is None:
                padded = F.pad(x, (self.conv_history_len, 0))
            else:
                if conv_state.shape != (batch_size, channels, self.conv_history_len):
                    raise ValueError(f"PLE conv_state shape {tuple(conv_state.shape)} must match {(batch_size, channels, self.conv_history_len)}.")
                padded = torch.cat((conv_state.to(self.conv1d.weight.dtype), x), dim=-1)
            next_conv_state = padded[:, :, -self.conv_history_len :].detach().to(input_dtype) if track_state else None

        conv_out = F.conv1d(
            padded,
            self.conv1d.weight,
            self.conv1d.bias,
            padding=0,
            dilation=self.conv_dilation,
            groups=self.hyper_hidden_size,
        )
        conv_out = F.silu(conv_out).to(input_dtype).transpose(1, 2)
        return conv_out, next_conv_state

    def forward(
        self,
        hidden_states: Tensor,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        state: PLELayerState | None = None,
        return_state: bool = False,
    ) -> tuple[Tensor, PLELayerState | None]:
        track_state = return_state or state is not None
        embeddings, next_token_context = self.ple_embedding(
            input_ids,
            token_context=state.token_context if state is not None else None,
            return_state=track_state,
        )
        embeddings = embeddings.to(dtype=hidden_states.dtype)

        key_normed = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
        value = self.value_proj(embeddings)
        query_normed = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))

        raw_gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        # Signed square-root compression prevents sigmoid saturation across streams.
        compressed_gate = raw_gate.abs().clamp_min(1e-6).sqrt() * raw_gate.sign()
        gated_value = (torch.sigmoid(compressed_gate) * value.unsqueeze(-2)).flatten(-2)
        gated_value_normed = self.norm_conv(gated_value)

        if attention_mask is not None:
            gated_value = apply_mask_to_padding_states(gated_value, attention_mask)
            gated_value_normed = apply_mask_to_padding_states(gated_value_normed, attention_mask)

        conv_out, next_conv_state = self._dilated_causal_conv(
            gated_value_normed,
            conv_state=state.conv_state if state is not None else None,
            track_state=track_state,
        )
        output = gated_value + conv_out

        next_state: PLELayerState | None = None
        if track_state:
            assert next_token_context is not None and next_conv_state is not None
            next_state = PLELayerState(token_context=next_token_context, conv_state=next_conv_state)
        return output, next_state
