"""Unit tests for Phase 3 Sparse MoE and Per-Layer N-gram Embedding (PLE)."""

import torch
import torch.nn.functional as F

from qwentorch.config import Qwen4Config
from qwentorch.model.moe import Qwen4SparseMoeBlock, compute_expert_utilization, load_balancing_loss_func
from qwentorch.model.ple import PLELayerState, Qwen4NGramEmbedding, Qwen4PLELayer, find_nth_prime_after


def test_sparse_moe_matches_dense_reference_and_backpropagates(micro_config: Qwen4Config) -> None:
    moe = Qwen4SparseMoeBlock(micro_config)
    batch_size, seq_len = 2, 6
    x = torch.randn(batch_size, seq_len, micro_config.hidden_size, requires_grad=True)

    out, router_logits = moe(x)
    assert out.shape == x.shape
    assert router_logits.shape == (batch_size * seq_len, micro_config.num_experts)

    # Verify normalized top-k weights sum to 1 and match a dense per-token reference.
    with torch.no_grad():
        flat_x = x.detach().reshape(-1, micro_config.hidden_size)
        logits, weights, indices = moe.gate(flat_x)
        torch.testing.assert_close(logits, router_logits.detach())
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones(batch_size * seq_len))

        ref_routed = torch.zeros_like(flat_x)
        for token_idx in range(flat_x.shape[0]):
            for k_idx in range(micro_config.num_experts_per_tok):
                exp_idx = int(indices[token_idx, k_idx].item())
                gate, up = F.linear(flat_x[token_idx], moe.experts.gate_up_proj[exp_idx]).chunk(2, dim=-1)
                exp_out = F.linear(F.silu(gate) * up, moe.experts.down_proj[exp_idx])
                ref_routed[token_idx] += weights[token_idx, k_idx] * exp_out

        ref_shared = torch.sigmoid(moe.shared_expert_gate(flat_x)) * moe.shared_expert(flat_x)
        expected = (ref_routed + ref_shared).reshape(batch_size, seq_len, micro_config.hidden_size)
        torch.testing.assert_close(out.detach(), expected, atol=1e-5, rtol=1e-5)

    out.sum().backward()
    assert x.grad is not None
    assert moe.gate.weight.grad is not None
    assert moe.experts.gate_up_proj.grad is not None
    assert moe.shared_expert.down_proj.weight.grad is not None
    assert moe.shared_expert_gate.weight.grad is not None


def test_load_balancing_loss_penalizes_skew_and_respects_padding() -> None:
    num_experts, top_k = 4, 2
    # Uniform routing: every expert gets equal probability and equal top-k frequency -> loss == top_k.
    uniform_logits = torch.zeros(16, num_experts)
    # Give each token a distinct top-2 pair cycling evenly across all 4 experts.
    for row in range(16):
        uniform_logits[row, row % num_experts] = 1e-4
        uniform_logits[row, (row + 1) % num_experts] = 1e-4
    uniform_loss = load_balancing_loss_func([uniform_logits], num_experts=num_experts, top_k=top_k)
    torch.testing.assert_close(uniform_loss, torch.tensor(float(top_k)), atol=1e-3, rtol=1e-3)

    # Collapsed routing: all tokens strongly prefer expert 0 -> strictly higher loss.
    skewed_logits = torch.tensor([[10.0, 0.0, -10.0, -10.0]] * 16)
    skewed_loss = load_balancing_loss_func([skewed_logits], num_experts=num_experts, top_k=top_k)
    assert skewed_loss.item() > uniform_loss.item()

    # Padding mask excludes collapsed padding tokens.
    mixed = torch.cat((uniform_logits[:8], skewed_logits[:8]), dim=0)
    mask = torch.tensor([1] * 8 + [0] * 8)
    masked_loss = load_balancing_loss_func([mixed], num_experts=num_experts, top_k=top_k, attention_mask=mask)
    unmasked_uniform = load_balancing_loss_func([uniform_logits[:8]], num_experts=num_experts, top_k=top_k)
    torch.testing.assert_close(masked_loss, unmasked_uniform, atol=1e-5, rtol=1e-5)

    util = compute_expert_utilization([skewed_logits], num_experts=num_experts, top_k=top_k)
    assert util.shape == (num_experts,)
    torch.testing.assert_close(util.sum(), torch.tensor(1.0))
    assert util[0].item() == 0.5 and util[1].item() == 0.5 and util[2].item() == 0.0


def test_ple_ngram_hashing_primes_and_eos_segment_isolation(micro_config: Qwen4Config) -> None:
    assert find_nth_prime_after(10, 1) == 11
    assert find_nth_prime_after(10, 3) == 17

    ngram_emb = Qwen4NGramEmbedding(micro_config, layer_idx=1, ple_layer_index=0)
    assert len(ngram_emb.head_vocab_sizes) == micro_config.ple_ngram_heads
    assert ngram_emb.padded_vocab_size % micro_config.make_ngram_vocab_size_divisible_by == 0

    eos = micro_config.eos_token_id
    # Tokens before EOS must not affect n-gram embeddings of tokens after EOS.
    seq_a = torch.tensor([[5, 6, 7, eos, 10, 11, 12]])
    seq_b = torch.tensor([[19, 20, 21, eos, 10, 11, 12]])
    with torch.no_grad():
        emb_a, _ = ngram_emb(seq_a)
        emb_b, _ = ngram_emb(seq_b)
    torch.testing.assert_close(emb_a[:, 4:, :], emb_b[:, 4:, :])
    assert not torch.allclose(emb_a[:, :3, :], emb_b[:, :3, :])


def test_ple_layer_is_causal_and_cached_decode_matches_full_forward(micro_config: Qwen4Config) -> None:
    ple = Qwen4PLELayer(micro_config, layer_idx=1, ple_layer_index=0)
    # Give dilated conv non-zero weights so cached dilated-conv state parity is genuinely exercised.
    with torch.no_grad():
        ple.conv1d.weight.normal_(mean=0.0, std=0.05)

    batch_size, seq_len = 2, 14
    hidden = torch.randn(batch_size, seq_len, micro_config.hyper_hidden_size, requires_grad=True)
    input_ids = torch.randint(1, micro_config.vocab_size, (batch_size, seq_len))

    full_out, full_state = ple(hidden, input_ids, return_state=True)
    assert full_out.shape == hidden.shape
    assert isinstance(full_state, PLELayerState)

    full_out.sum().backward()
    assert hidden.grad is not None
    assert ple.ple_embedding.ngram_embedding.weight.grad is not None
    assert ple.conv1d.weight.grad is not None

    # Strict causality: perturbing future tokens & hidden states leaves earlier outputs identical.
    with torch.no_grad():
        hidden_det = hidden.detach()
        hidden_future = hidden_det.clone()
        hidden_future[:, 7:, :] += 10.0
        ids_future = input_ids.clone()
        ids_future[:, 7:] = (ids_future[:, 7:] + 1) % (micro_config.vocab_size - 1) + 1

        out_base, _ = ple(hidden_det, input_ids)
        out_pert, _ = ple(hidden_future, ids_future)
        torch.testing.assert_close(out_base[:, :7, :], out_pert[:, :7, :], atol=1e-5, rtol=1e-5)

        # Prefill 4 tokens, then decode remaining 10 token-by-token (crossing ngram_size=3 & conv history=9).
        prefill_out, cache_state = ple(hidden_det[:, :4], input_ids[:, :4], return_state=True)
        outputs = [prefill_out]
        for step in range(4, seq_len):
            step_out, cache_state = ple(hidden_det[:, step : step + 1], input_ids[:, step : step + 1], state=cache_state)
            outputs.append(step_out)

        stepped_out = torch.cat(outputs, dim=1)
        assert cache_state is not None
        torch.testing.assert_close(stepped_out, out_base, atol=1e-5, rtol=1e-5)
        assert torch.equal(cache_state.token_context, full_state.token_context)
        torch.testing.assert_close(cache_state.conv_state, full_state.conv_state, atol=1e-5, rtol=1e-5)
