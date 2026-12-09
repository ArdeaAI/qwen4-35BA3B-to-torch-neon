"""Unit tests for Phase 1 core model primitives (norms, partial RoPE, GatedResidual)."""

import pytest
import torch
import torch.nn.functional as F

from qwentorch.config import OutputGateType, Qwen4Config
from qwentorch.model.norms import Qwen4RMSNorm, Qwen4RMSNormGated
from qwentorch.model.residual import Qwen4GatedResidual, expand_hyper_streams, inject_hyper_residual
from qwentorch.model.rope import Qwen4RotaryEmbedding, apply_rotary_pos_emb


def test_rmsnorm_is_one_centered_and_preserves_dtype() -> None:
    norm = Qwen4RMSNorm(16, eps=1e-6)
    assert torch.equal(norm.weight, torch.zeros(16))

    x = torch.randn(2, 5, 16, dtype=torch.bfloat16) * 10.0
    out = norm(x)
    assert out.shape == x.shape
    assert out.dtype == torch.bfloat16

    expected = (x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    torch.testing.assert_close(out, expected)

    with torch.no_grad():
        norm.weight.fill_(0.5)
    scaled_out = norm(x)
    torch.testing.assert_close(scaled_out.float(), (expected.float() * 1.5), atol=2e-2, rtol=2e-2)


def test_rmsnorm_group_size_isolates_parallel_streams() -> None:
    stream_dim = 8
    hc_count = 4
    grouped_norm = Qwen4RMSNorm(stream_dim * hc_count, group_size=stream_dim, eps=1e-6)
    single_norm = Qwen4RMSNorm(stream_dim, eps=1e-6)
    ungrouped_norm = Qwen4RMSNorm(stream_dim * hc_count, eps=1e-6)

    base = torch.randn(2, 3, stream_dim)
    stream_list = [base * 1.0, base * 10.0, base * 100.0, base * 0.1]
    streams = torch.cat(stream_list, dim=-1)

    grouped_out = grouped_norm(streams)
    expected = torch.cat([single_norm(stream) for stream in stream_list], dim=-1)
    torch.testing.assert_close(grouped_out, expected)
    assert not torch.allclose(grouped_out, ungrouped_norm(streams))


def test_rmsnorm_validation_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="divisible"):
        Qwen4RMSNorm(16, group_size=5)
    with pytest.raises(ValueError, match="positive"):
        Qwen4RMSNorm(0)

    norm = Qwen4RMSNorm(8)
    with pytest.raises(ValueError, match="last dimension"):
        norm(torch.randn(2, 4))


@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
def test_rmsnorm_gated_math_and_gradients(activation: OutputGateType) -> None:
    norm = Qwen4RMSNormGated(12, eps=1e-6, activation=activation)
    assert torch.equal(norm.weight, torch.ones(12))

    x = torch.randn(2, 4, 12, requires_grad=True)
    gate = torch.randn(2, 4, 12, requires_grad=True)
    out = norm(x, gate)

    rms = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    gate_act = F.silu(gate) if activation == "silu" else torch.sigmoid(gate)
    torch.testing.assert_close(out, rms * gate_act)

    out.sum().backward()
    assert x.grad is not None and gate.grad is not None and norm.weight.grad is not None


def test_rmsnorm_gated_rejects_mismatched_gate_shape() -> None:
    norm = Qwen4RMSNormGated(8, activation="sigmoid")
    with pytest.raises(ValueError, match="Gate shape"):
        norm(torch.randn(2, 3, 8), torch.randn(2, 4, 8))


def test_partial_rope_leaves_nope_channels_untouched_and_preserves_relative_dot_product(micro_config: Qwen4Config) -> None:
    rope = Qwen4RotaryEmbedding(micro_config)
    batch_size, seq_len = 2, 7
    hidden = torch.randn(batch_size, seq_len, micro_config.hidden_size)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)

    cos, sin = rope(hidden, position_ids)
    assert cos.shape == (batch_size, seq_len, micro_config.rotary_dim)
    assert sin.shape == (batch_size, seq_len, micro_config.rotary_dim)

    query = torch.randn(batch_size, micro_config.num_attention_heads, seq_len, micro_config.head_dim)
    key = torch.randn(batch_size, micro_config.num_key_value_heads, seq_len, micro_config.head_dim)
    q_rot, k_rot = apply_rotary_pos_emb(query, key, cos=cos, sin=sin)

    rotary_dim = micro_config.rotary_dim
    # Trailing (head_dim - rotary_dim) dimensions must remain exact copies.
    assert torch.equal(q_rot[..., rotary_dim:], query[..., rotary_dim:])
    assert torch.equal(k_rot[..., rotary_dim:], key[..., rotary_dim:])
    # Rotary subspace is orthogonal, so L2 norm is preserved.
    torch.testing.assert_close(q_rot[..., :rotary_dim].norm(dim=-1), query[..., :rotary_dim].norm(dim=-1))

    # Relative position property: <R(p)u, R(q)v> depends only on (p - q).
    u = torch.randn(1, 1, 1, micro_config.head_dim)
    v = torch.randn(1, 1, 1, micro_config.head_dim)
    u_pair = u.expand(1, 1, seq_len, -1)
    v_pair = v.expand(1, 1, seq_len, -1)
    u_rot, v_rot = apply_rotary_pos_emb(u_pair, v_pair, cos=cos[:1], sin=sin[:1])
    dot_0_2 = (u_rot[0, 0, 0] * v_rot[0, 0, 2]).sum()
    dot_3_5 = (u_rot[0, 0, 3] * v_rot[0, 0, 5]).sum()
    torch.testing.assert_close(dot_0_2, dot_3_5, atol=1e-5, rtol=1e-5)

    # Single-tensor overload (query only).
    q_only = apply_rotary_pos_emb(query, cos=cos, sin=sin)
    torch.testing.assert_close(q_only, q_rot)


def test_mrope_interleaved_axes_match_2d_for_text_and_mix_3d_grids(micro_config: Qwen4Config) -> None:
    rope = Qwen4RotaryEmbedding(micro_config)
    hidden = torch.randn(1, 4, micro_config.hidden_size)
    pos_2d = torch.tensor([[0, 1, 2, 3]])
    pos_3d_same = pos_2d.unsqueeze(0).expand(3, -1, -1)

    cos_2d, sin_2d = rope(hidden, pos_2d)
    cos_3d_same, sin_3d_same = rope(hidden, pos_3d_same)
    torch.testing.assert_close(cos_2d, cos_3d_same)
    torch.testing.assert_close(sin_2d, sin_3d_same)

    # Distinct T, H, W positions must alter only the interleaved H/W frequency slots (1 and 2 in micro's (2, 1, 1) layout).
    pos_3d_distinct = torch.tensor(
        [
            [[0, 1, 2, 3]],
            [[10, 11, 12, 13]],
            [[20, 21, 22, 23]],
        ]
    )
    cos_mixed, _ = rope(hidden, pos_3d_distinct)
    # T slots (0 and 3) match 2D text; H slot (1) and W slot (2) differ.
    torch.testing.assert_close(cos_mixed[..., 0], cos_2d[..., 0])
    torch.testing.assert_close(cos_mixed[..., 3], cos_2d[..., 3])
    assert not torch.allclose(cos_mixed[..., 1], cos_2d[..., 1])
    assert not torch.allclose(cos_mixed[..., 2], cos_2d[..., 2])

    with pytest.raises(ValueError, match="position_ids"):
        rope(hidden, torch.zeros(2, 1, 4))


def test_gated_residual_stream_expansion_mixing_injection_and_collapse(micro_config: Qwen4Config) -> None:
    batch_size, seq_len = 2, 5
    base_hidden = torch.randn(batch_size, seq_len, micro_config.hidden_size)
    hyper_hidden = expand_hyper_streams(base_hidden, micro_config.hc_count)
    assert hyper_hidden.shape == (batch_size, seq_len, micro_config.hyper_hidden_size)

    gated_res = Qwen4GatedResidual(micro_config, use_combine=True)
    assert gated_res.block_inject_weight is not None
    with torch.no_grad():
        gated_res.block_inject_weight.weight.zero_()

    hyper_input = hyper_hidden.detach().requires_grad_(True)
    mixed, injection_weights = gated_res.prepare(hyper_input)
    assert mixed.shape == (batch_size, seq_len, micro_config.hidden_size)
    assert injection_weights.shape == (batch_size, seq_len, micro_config.hc_count)
    # Zero block_inject_weight yields 2 * sigmoid(0) == 1.0 unit injection across all streams.
    torch.testing.assert_close(injection_weights, torch.ones_like(injection_weights))

    block_output = torch.randn(batch_size, seq_len, micro_config.hidden_size, requires_grad=True)
    updated_hyper = inject_hyper_residual(hyper_input, block_output, injection_weights)
    assert updated_hyper.shape == hyper_input.shape
    expected_updated = hyper_input + expand_hyper_streams(block_output, micro_config.hc_count)
    torch.testing.assert_close(updated_hyper, expected_updated)

    # Verify gradients flow through mixer and residual injection.
    (updated_hyper.sum() + mixed.sum()).backward()
    assert hyper_input.grad is not None
    assert block_output.grad is not None
    assert gated_res.input_mix_weight_down.weight.grad is not None
    assert gated_res.input_mix_weight_up.weight.grad is not None
    assert gated_res.block_inject_weight.weight.grad is not None

    # Final stream collapse mode (`use_combine=False`).
    collapser = Qwen4GatedResidual(micro_config, use_combine=False)
    assert collapser.block_inject_weight is None
    collapsed = collapser.collapse(hyper_hidden)
    assert collapsed.shape == (batch_size, seq_len, micro_config.hidden_size)
    forwarded = collapser(hyper_hidden)
    assert isinstance(forwarded, torch.Tensor)
    torch.testing.assert_close(forwarded, collapsed)

    with pytest.raises(RuntimeError, match="use_combine=True"):
        collapser.prepare(hyper_hidden)
    with pytest.raises(ValueError, match="hyper-connection features"):
        collapser.collapse(base_hidden)
