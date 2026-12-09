"""Unit tests for Phase 2 hybrid attention mechanisms (Gated DeltaNet and QSA)."""

import pytest
import torch
import torch.nn.functional as F

from qwentorch.config import Qwen4Config
from qwentorch.model.deltanet import (
    DeltaNetState,
    Qwen4GatedDeltaNet,
    chunk_gated_delta_rule,
    recurrent_gated_delta_rule,
)
from qwentorch.model.qsa import (
    QSACacheState,
    Qwen4SparseAttention,
    build_compression_mask,
    build_selection_mask,
    repeat_kv,
)
from qwentorch.model.rope import Qwen4RotaryEmbedding, apply_rotary_pos_emb


@pytest.mark.parametrize(("seq_len", "chunk_size", "use_initial_state"), [(8, 4, False), (11, 4, False), (11, 4, True), (5, 8, True)])
def test_chunk_and_recurrent_gated_delta_rule_match(seq_len: int, chunk_size: int, use_initial_state: bool) -> None:
    batch_size, num_k_heads, num_v_heads, head_k_dim, head_v_dim = 2, 2, 4, 8, 8
    query = torch.randn(batch_size, seq_len, num_k_heads, head_k_dim)
    key = torch.randn(batch_size, seq_len, num_k_heads, head_k_dim)
    value = torch.randn(batch_size, seq_len, num_v_heads, head_v_dim)
    decay = -F.softplus(torch.randn(batch_size, seq_len, num_v_heads))
    beta = torch.sigmoid(torch.randn(batch_size, seq_len, num_v_heads))
    initial_state = torch.randn(batch_size, num_v_heads, head_k_dim, head_v_dim) if use_initial_state else None

    chunk_out, chunk_state = chunk_gated_delta_rule(
        query,
        key,
        value,
        decay,
        beta,
        chunk_size=chunk_size,
        initial_state=initial_state,
        output_final_state=True,
        use_qk_l2norm=True,
    )
    rec_out, rec_state = recurrent_gated_delta_rule(
        query,
        key,
        value,
        decay,
        beta,
        initial_state=initial_state,
        output_final_state=True,
        use_qk_l2norm=True,
    )

    assert chunk_state is not None and rec_state is not None
    torch.testing.assert_close(chunk_out, rec_out, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(chunk_state, rec_state, atol=1e-4, rtol=1e-4)


def test_gated_deltanet_is_strictly_causal_and_backpropagates(micro_config: Qwen4Config) -> None:
    deltanet = Qwen4GatedDeltaNet(micro_config, layer_idx=0, chunk_size=4)
    x = torch.randn(2, 10, micro_config.hidden_size, requires_grad=True)

    full_out, state = deltanet(x)
    assert state is None
    assert full_out.shape == x.shape

    full_out.sum().backward()
    assert x.grad is not None
    assert deltanet.A_log.grad is not None
    assert deltanet.dt_bias.grad is not None
    assert deltanet.conv1d.weight.grad is not None

    # Perturbing future tokens (t >= 5) must leave outputs at positions t < 5 unchanged.
    with torch.no_grad():
        x_perturbed = x.detach().clone()
        x_perturbed[:, 5:, :] += 10.0
        out_base, _ = deltanet(x.detach())
        out_perturbed, _ = deltanet(x_perturbed)
        torch.testing.assert_close(out_base[:, :5, :], out_perturbed[:, :5, :], atol=1e-5, rtol=1e-5)
        assert not torch.allclose(out_base[:, 5:, :], out_perturbed[:, 5:, :])


def test_gated_deltanet_cached_decode_matches_full_forward(micro_config: Qwen4Config) -> None:
    deltanet = Qwen4GatedDeltaNet(micro_config, layer_idx=0, chunk_size=4)
    deltanet.eval()
    x = torch.randn(2, 11, micro_config.hidden_size)

    with torch.no_grad():
        full_out, full_state = deltanet(x, return_state=True)
        assert full_state is not None

        # Prefill first 5 tokens, then decode token-by-token (crossing chunk & conv kernel boundaries).
        prefill_out, cache_state = deltanet(x[:, :5], return_state=True)
        assert isinstance(cache_state, DeltaNetState)
        outputs = [prefill_out]
        for step in range(5, x.shape[1]):
            step_out, cache_state = deltanet(x[:, step : step + 1], state=cache_state)
            outputs.append(step_out)

        stepped_out = torch.cat(outputs, dim=1)
        assert cache_state is not None
        torch.testing.assert_close(stepped_out, full_out, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(cache_state.conv_state, full_state.conv_state, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cache_state.recurrent_state, full_state.recurrent_state, atol=1e-4, rtol=1e-4)


def test_gated_deltanet_padding_mask_handles_padded_tokens(micro_config: Qwen4Config) -> None:
    deltanet = Qwen4GatedDeltaNet(micro_config, layer_idx=0, chunk_size=4)
    x = torch.randn(2, 6, micro_config.hidden_size)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1]])

    x_modified_pad = x.clone()
    x_modified_pad[0, 4:] = 999.0
    x_modified_pad[1, :2] = -999.0

    with torch.no_grad():
        out_a, _ = deltanet(x, attention_mask=mask)
        out_b, _ = deltanet(x_modified_pad, attention_mask=mask)
    torch.testing.assert_close(out_a, out_b, atol=1e-5, rtol=1e-5)


def test_qsa_matches_dense_causal_gated_gqa_within_budget(micro_config: Qwen4Config) -> None:
    # micro_config has indexer_budget=8, indexer_compress_ratio=2; seq_len=7 fits strictly within budget.
    qsa = Qwen4SparseAttention(micro_config, layer_idx=3)
    rope = Qwen4RotaryEmbedding(micro_config)
    qsa.eval()

    batch_size, seq_len = 2, 7
    x = torch.randn(batch_size, seq_len, micro_config.hidden_size)
    pos_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    pos_emb = rope(x, pos_ids)

    with torch.no_grad():
        qsa_out, _ = qsa(x, pos_emb, deterministic_indexer=True)

        # Reference dense causal output-gated GQA with identical weights.
        q_and_gate = qsa.q_proj(x).reshape(batch_size, seq_len, qsa.num_attention_heads, qsa.head_dim * 2)
        q, gate = torch.chunk(q_and_gate, 2, dim=-1)
        gate = gate.reshape(batch_size, seq_len, qsa.num_attention_heads * qsa.head_dim)
        q = qsa.q_norm(q).transpose(1, 2)
        k = qsa.k_norm(qsa.k_proj(x).reshape(batch_size, seq_len, qsa.num_key_value_heads, qsa.head_dim)).transpose(1, 2)
        v = qsa.v_proj(x).reshape(batch_size, seq_len, qsa.num_key_value_heads, qsa.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos=pos_emb[0], sin=pos_emb[1])

        k_rep = repeat_kv(k, qsa.num_key_value_groups)
        v_rep = repeat_kv(v, qsa.num_key_value_groups)
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))
        scores = (torch.matmul(q, k_rep.transpose(-1, -2)) * qsa.scaling).masked_fill(~causal_mask, float("-inf"))
        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        dense_out = torch.matmul(weights, v_rep).transpose(1, 2).reshape(batch_size, seq_len, -1)
        dense_out = qsa.o_proj(dense_out * torch.sigmoid(gate))

    torch.testing.assert_close(qsa_out, dense_out, atol=1e-5, rtol=1e-5)


def test_qsa_enforces_budget_and_causality_beyond_budget(micro_config: Qwen4Config) -> None:
    # micro_config: indexer_budget=8, compress_ratio=2 -> max selected keys = 8 + (2 - 1) = 9.
    qsa = Qwen4SparseAttention(micro_config, layer_idx=3)
    rope = Qwen4RotaryEmbedding(micro_config)
    batch_size, seq_len = 2, 17
    x = torch.randn(batch_size, seq_len, micro_config.hidden_size, requires_grad=True)
    pos_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    pos_emb = rope(x, pos_ids)

    compression_mask = build_compression_mask(batch_size, seq_len, device=x.device)
    topk_indices, _, _ = qsa.indexer(x, pos_emb, compression_mask, deterministic=True)
    selection_mask = build_selection_mask(topk_indices, kv_length=seq_len)

    # Every query attends to at least 1 key, at most budget + (compress_ratio - 1) keys, and zero future keys.
    counts_per_query = selection_mask.sum(dim=-1)
    max_allowed = micro_config.indexer_budget + micro_config.indexer_compress_ratio - 1
    assert (counts_per_query >= 1).all()
    assert (counts_per_query <= max_allowed).all()
    # At position 16 (17 tokens), sparsity must actually prune keys (< 17).
    assert (counts_per_query[:, -1] <= max_allowed).all()
    assert (counts_per_query[:, -1] < seq_len).all()

    future_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    assert not selection_mask[:, future_mask].any()

    # End-to-end causality check + gradient flow.
    out, _ = qsa(x, pos_emb, deterministic_indexer=True)
    out.sum().backward()
    assert x.grad is not None and qsa.q_proj.weight.grad is not None and qsa.o_proj.weight.grad is not None

    with torch.no_grad():
        x_future_perturbed = x.detach().clone()
        x_future_perturbed[:, 9:, :] += 25.0
        out_base, _ = qsa(x.detach(), pos_emb, deterministic_indexer=True)
        out_pert, _ = qsa(x_future_perturbed, pos_emb, deterministic_indexer=True)
        torch.testing.assert_close(out_base[:, :9, :], out_pert[:, :9, :], atol=1e-5, rtol=1e-5)


def test_qsa_cached_decode_matches_full_forward_across_blocks_and_budget(micro_config: Qwen4Config) -> None:
    qsa = Qwen4SparseAttention(micro_config, layer_idx=3)
    rope = Qwen4RotaryEmbedding(micro_config)
    qsa.eval()

    batch_size, seq_len = 2, 15  # Exceeds budget=8 and crosses multiple compress_ratio=2 block boundaries.
    x = torch.randn(batch_size, seq_len, micro_config.hidden_size)
    pos_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    full_pos_emb = rope(x, pos_ids)

    with torch.no_grad():
        full_out, full_state = qsa(x, full_pos_emb, return_state=True, deterministic_indexer=True)
        assert isinstance(full_state, QSACacheState)

        # Prefill 5 tokens (2 complete blocks + 1 tail token), then decode remaining 10 one by one.
        prefill_pos_emb = rope(x[:, :5], pos_ids[:, :5])
        prefill_out, cache_state = qsa(x[:, :5], prefill_pos_emb, return_state=True, deterministic_indexer=True)
        outputs = [prefill_out]
        for step in range(5, seq_len):
            step_pos_emb = rope(x[:, step : step + 1], pos_ids[:, step : step + 1])
            step_out, cache_state = qsa(x[:, step : step + 1], step_pos_emb, state=cache_state, deterministic_indexer=True)
            outputs.append(step_out)

        stepped_out = torch.cat(outputs, dim=1)
        assert cache_state is not None
        torch.testing.assert_close(stepped_out, full_out, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cache_state.key_states, full_state.key_states, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cache_state.value_states, full_state.value_states, atol=1e-5, rtol=1e-5)


def test_qsa_padded_sequences_stay_finite_with_clean_gradients(micro_config: Qwen4Config) -> None:
    qsa = Qwen4SparseAttention(micro_config, layer_idx=3)
    rope = Qwen4RotaryEmbedding(micro_config)
    batch_size, seq_len = 2, 12
    x = torch.randn(batch_size, seq_len, micro_config.hidden_size, requires_grad=True)
    # Mix left-padding and right-padding in the same batch.
    padding_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
        ]
    )
    pos_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    pos_emb = rope(x, pos_ids)

    out, _ = qsa(x, pos_emb, attention_mask=padding_mask, deterministic_indexer=True)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS backend not available")
def test_hybrid_attention_runs_forward_and_backward_on_mps(micro_config: Qwen4Config) -> None:
    device = torch.device("mps")
    deltanet = Qwen4GatedDeltaNet(micro_config, layer_idx=0, chunk_size=4).to(device)
    qsa = Qwen4SparseAttention(micro_config, layer_idx=3).to(device)
    rope = Qwen4RotaryEmbedding(micro_config).to(device)

    x = torch.randn(2, 13, micro_config.hidden_size, device=device, requires_grad=True)
    pos_ids = torch.arange(13, device=device).unsqueeze(0).expand(2, -1)
    pos_emb = rope(x, pos_ids)

    gdn_out, _ = deltanet(x)
    qsa_out, _ = qsa(gdn_out, pos_emb, deterministic_indexer=True)
    qsa_out.sum().backward()

    assert torch.isfinite(qsa_out).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()
