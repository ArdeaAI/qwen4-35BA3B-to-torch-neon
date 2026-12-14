"""Unit tests for Closed-Form Gradient-Delta Memory (GDM) and control variants."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from qwentorch.config import GDMMode, Qwen4Config
from qwentorch.engine.device import seed_everything
from qwentorch.model.cache import Qwen4HybridCache
from qwentorch.model.decoder import Qwen4DecoderLayer, Qwen4ForCausalLM
from qwentorch.model.deltanet import chunk_gated_delta_rule
from qwentorch.model.gdm import (
    GDMState,
    GradientDeltaMemory,
    chunk_additive_linear_rule,
    recurrent_additive_linear_rule,
)

_ACTIVE_GDM_MODES: tuple[GDMMode, ...] = ("gradient_delta", "gradient_additive", "token_delta")


@pytest.mark.parametrize(("seq_len", "chunk_size", "use_initial_state"), [(8, 4, False), (11, 4, False), (11, 4, True), (5, 8, True)])
def test_chunk_and_recurrent_additive_linear_rule_match(seq_len: int, chunk_size: int, use_initial_state: bool) -> None:
    batch_size, num_k_heads, num_v_heads, head_k_dim, head_v_dim = 2, 2, 4, 8, 8
    query = torch.randn(batch_size, seq_len, num_k_heads, head_k_dim)
    key = torch.randn(batch_size, seq_len, num_k_heads, head_k_dim)
    value = torch.randn(batch_size, seq_len, num_v_heads, head_v_dim)
    decay = -F.softplus(torch.randn(batch_size, seq_len, num_v_heads))
    beta = torch.sigmoid(torch.randn(batch_size, seq_len, num_v_heads))
    initial_state = torch.randn(batch_size, num_v_heads, head_k_dim, head_v_dim) if use_initial_state else None

    chunk_out, chunk_state = chunk_additive_linear_rule(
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
    rec_out, rec_state = recurrent_additive_linear_rule(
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


def test_delta_rule_self_damps_and_overwrites_while_additive_rule_overshoots() -> None:
    """Verify the analytical fixed-point and overwrite properties separating delta vs additive rules."""
    num_steps = 12
    head_dim = 4
    k_vec = torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 1, head_dim)
    v_vec = torch.tensor([0.0, 1.0, 0.0, 0.0]).view(1, 1, 1, head_dim)

    query = k_vec.expand(1, num_steps, 1, head_dim).clone()
    key = k_vec.expand(1, num_steps, 1, head_dim).clone()
    value = v_vec.expand(1, num_steps, 1, head_dim).clone()
    decay = torch.zeros(1, num_steps, 1)
    beta = torch.full((1, num_steps, 1), 0.5)

    delta_out, delta_state = chunk_gated_delta_rule(query, key, value, decay, beta, chunk_size=4, output_final_state=True, use_qk_l2norm=True)
    add_out, add_state = chunk_additive_linear_rule(query, key, value, decay, beta, chunk_size=4, output_final_state=True, use_qk_l2norm=True)
    assert delta_state is not None and add_state is not None

    # Query scaling is 1 / sqrt(head_dim) = 0.5; delta converges to (1 - 0.5^12) * 0.5, additive grows to 12 * 0.5 * 0.5 = 3.0.
    scale = head_dim**-0.5
    expected_delta_final = (1.0 - 0.5**num_steps) * scale
    expected_add_final = (num_steps * 0.5) * scale
    torch.testing.assert_close(delta_out[0, -1, 0, 1], torch.tensor(expected_delta_final), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(add_out[0, -1, 0, 1], torch.tensor(expected_add_final), atol=1e-4, rtol=1e-4)
    assert delta_state.norm().item() < add_state.norm().item() * 0.25

    # Mid-sequence belief revision: flip value from +v to -v with high write rate beta=0.9.
    flip_val = -v_vec
    beta_flip = torch.full((1, 1, 1), 0.9)
    delta_flip, _ = chunk_gated_delta_rule(k_vec, k_vec, flip_val, torch.zeros(1, 1, 1), beta_flip, initial_state=delta_state, use_qk_l2norm=True)
    add_flip, _ = chunk_additive_linear_rule(k_vec, k_vec, flip_val, torch.zeros(1, 1, 1), beta_flip, initial_state=add_state, use_qk_l2norm=True)

    # Delta rule flips sign immediately after one contradictory observation; additive remains stuck with stale positive sign.
    assert delta_flip[0, 0, 0, 1].item() < 0.0
    assert add_flip[0, 0, 0, 1].item() > 0.0


def test_gdm_vanishing_gradient_target_suppresses_predictable_tokens(micro_config: Qwen4Config) -> None:
    """When base_logits predicts x_t with probability ~1, gradient_delta writes ~0 while token_delta still writes."""
    cfg_grad = replace(micro_config, gdm_mode="gradient_delta")
    cfg_tok = replace(micro_config, gdm_mode="token_delta")

    seed_everything(99)
    gdm_grad = GradientDeltaMemory(cfg_grad)
    seed_everything(99)
    gdm_tok = GradientDeltaMemory(cfg_tok)
    with torch.no_grad():
        gdm_grad.out_proj.weight.normal_(mean=0.0, std=0.1)
        gdm_tok.out_proj.weight.copy_(gdm_grad.out_proj.weight)

    batch_size, seq_len = 2, 6
    hidden = torch.randn(batch_size, seq_len, micro_config.hidden_size)
    input_ids = torch.randint(1, micro_config.vocab_size, (batch_size, seq_len))
    lm_weight = torch.randn(micro_config.vocab_size, micro_config.hidden_size) * 0.05

    # Construct base_logits that predict input_ids[:, t] with near-certainty at position t - 1.
    perfect_logits = torch.full((batch_size, seq_len, micro_config.vocab_size), -50.0)
    for b_idx in range(batch_size):
        for pos in range(seq_len - 1):
            perfect_logits[b_idx, pos, int(input_ids[b_idx, pos + 1].item())] = 50.0

    with torch.no_grad():
        delta_grad, state_grad = gdm_grad(hidden, input_ids, perfect_logits, lm_weight, return_state=True)
        delta_tok, state_tok = gdm_tok(hidden, input_ids, perfect_logits, lm_weight, return_state=True)

    assert state_grad is not None and state_tok is not None
    assert delta_grad.abs().max().item() < 1e-5
    assert state_grad.recurrent_state.abs().max().item() < 1e-5
    assert state_tok.recurrent_state.norm().item() > 1e-2
    assert delta_tok.abs().max().item() > 1e-4


def test_gdm_zero_init_matches_baseline_and_preserves_exact_backbone_init_and_param_parity(micro_config: Qwen4Config) -> None:
    seed_everything(1234)
    baseline = Qwen4ForCausalLM(micro_config)
    base_params = dict(baseline.named_parameters())
    assert baseline.gdm is None
    assert baseline.parameter_breakdown()["gdm"] == 0

    gdm_models: dict[GDMMode, Qwen4ForCausalLM] = {}
    for mode in _ACTIVE_GDM_MODES:
        seed_everything(1234)
        gdm_models[mode] = Qwen4ForCausalLM(replace(micro_config, gdm_mode=mode))

    # Every backbone and lm_head parameter must match baseline bit-for-bit at initialization.
    for mode, model in gdm_models.items():
        for name, param in base_params.items():
            other = dict(model.named_parameters())[name]
            assert torch.equal(param, other), f"Initial parameter mismatch on {name} for mode={mode}."

    # All three GDM arms must have identical total and GDM parameter counts and identical initial GDM weights.
    breakdowns = {mode: model.parameter_breakdown() for mode, model in gdm_models.items()}
    ref_total = breakdowns["gradient_delta"]["total"]
    ref_gdm = breakdowns["gradient_delta"]["gdm"]
    assert ref_gdm > 0
    for mode in _ACTIVE_GDM_MODES:
        assert breakdowns[mode]["total"] == ref_total
        assert breakdowns[mode]["gdm"] == ref_gdm
        assert breakdowns[mode]["total"] == sum(v for k, v in breakdowns[mode].items() if k not in ("base_without_ple_and_mtp", "total"))

    # Because out_proj is zero-initialized, initial forward logits match baseline identically.
    input_ids = torch.randint(1, micro_config.vocab_size, (2, 10))
    baseline.eval()
    with torch.no_grad():
        base_out = baseline(input_ids, labels=input_ids, deterministic_indexer=True)
        for mode, model in gdm_models.items():
            model.eval()
            out = model(input_ids, labels=input_ids, deterministic_indexer=True)
            assert out.base_ce_loss is not None
            assert base_out.ce_loss is not None and out.ce_loss is not None
            torch.testing.assert_close(out.logits, base_out.logits, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(out.ce_loss, base_out.ce_loss, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(out.base_ce_loss, base_out.ce_loss, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("gdm_mode", _ACTIVE_GDM_MODES)
def test_gdm_strict_causality_and_gradient_flow(micro_config: Qwen4Config, gdm_mode: GDMMode) -> None:
    config = replace(micro_config, gdm_mode=gdm_mode, gdm_chunk_size=4)
    model = Qwen4ForCausalLM(config)
    assert model.gdm is not None

    input_ids = torch.randint(1, config.vocab_size, (2, 12))

    # Step 1 from zero-init: out_proj receives non-zero gradient immediately.
    out_zero = model(input_ids, labels=input_ids, deterministic_indexer=True)
    assert out_zero.loss is not None and out_zero.ce_loss is not None and out_zero.base_ce_loss is not None and out_zero.aux_loss is not None
    expected_loss = out_zero.ce_loss + config.router_aux_loss_coef * out_zero.aux_loss + config.gdm_base_loss_weight * out_zero.base_ce_loss
    torch.testing.assert_close(out_zero.loss, expected_loss)
    out_zero.loss.backward()
    assert model.gdm.out_proj.weight.grad is not None and model.gdm.out_proj.weight.grad.abs().sum().item() > 0.0

    # With non-zero out_proj, all internal GDM parameters receive finite non-zero gradients.
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.gdm.out_proj.weight.normal_(mean=0.0, std=0.05)
    out = model(input_ids, labels=input_ids, deterministic_indexer=True)
    assert out.loss is not None
    out.loss.backward()
    for name, param in model.gdm.named_parameters():
        assert param.grad is not None, f"Missing gradient on gdm.{name} for mode={gdm_mode}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on gdm.{name} for mode={gdm_mode}"

    # Strict causality: editing tokens at t >= 6 cannot alter logits at t < 6.
    model.eval()
    with torch.no_grad():
        perturbed = input_ids.clone()
        perturbed[:, 6:] = (perturbed[:, 6:] + 3) % (config.vocab_size - 1) + 1
        logits_base = model(input_ids, deterministic_indexer=True).logits
        logits_pert = model(perturbed, deterministic_indexer=True).logits
        torch.testing.assert_close(logits_base[:, :6, :], logits_pert[:, :6, :], atol=1e-5, rtol=1e-5)
        assert not torch.allclose(logits_base[:, 6:, :], logits_pert[:, 6:, :])


@pytest.mark.parametrize("gdm_mode", _ACTIVE_GDM_MODES)
def test_gdm_cached_decode_and_multi_segment_match_full_forward(micro_config: Qwen4Config, gdm_mode: GDMMode) -> None:
    config = replace(micro_config, gdm_mode=gdm_mode, gdm_chunk_size=4)
    model = Qwen4ForCausalLM(config)
    assert model.gdm is not None

    layer_1 = model.model.layers[1]
    assert isinstance(layer_1, Qwen4DecoderLayer) and layer_1.ple is not None
    with torch.no_grad():
        layer_1.ple.conv1d.weight.normal_(mean=0.0, std=0.05)
        model.gdm.out_proj.weight.normal_(mean=0.0, std=0.05)

    model.eval()
    batch_size, seq_len = 2, 15
    input_ids = torch.randint(1, config.vocab_size, (batch_size, seq_len))

    with torch.no_grad():
        full_logits = model(input_ids, deterministic_indexer=True).logits

        # 1. Prefill 5 tokens + token-by-token decode.
        cache_step = Qwen4HybridCache()
        prefill = model(input_ids[:, :5], cache=cache_step, use_cache=True, deterministic_indexer=True)
        assert isinstance(cache_step.get_gdm(), GDMState)
        step_chunks = [prefill.logits]
        for pos in range(5, seq_len):
            step_out = model(input_ids[:, pos : pos + 1], cache=cache_step, use_cache=True, deterministic_indexer=True)
            step_chunks.append(step_out.logits)
        torch.testing.assert_close(torch.cat(step_chunks, dim=1), full_logits, atol=1e-4, rtol=1e-4)

        # 2. Multi-segment cached forward (mirroring probe evaluation segments).
        cache_seg = Qwen4HybridCache()
        seg_chunks = []
        for start, end in ((0, 4), (4, 9), (9, 13), (13, seq_len)):
            seg_out = model(input_ids[:, start:end], cache=cache_seg, use_cache=True, deterministic_indexer=True)
            seg_chunks.append(seg_out.logits)
        torch.testing.assert_close(torch.cat(seg_chunks, dim=1), full_logits, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("gdm_mode", _ACTIVE_GDM_MODES)
def test_gdm_padding_mask_isolates_padded_tokens_and_stays_finite(micro_config: Qwen4Config, gdm_mode: GDMMode) -> None:
    config = replace(micro_config, gdm_mode=gdm_mode, gdm_chunk_size=4)
    model = Qwen4ForCausalLM(config)
    assert model.gdm is not None
    with torch.no_grad():
        model.gdm.out_proj.weight.normal_(mean=0.0, std=0.05)

    input_ids = torch.randint(1, config.vocab_size, (2, 10))
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
            [0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        ]
    )
    labels = input_ids.masked_fill(attention_mask == 0, -100)

    out = model(input_ids, attention_mask=attention_mask, labels=labels, deterministic_indexer=True)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert model.gdm.out_proj.weight.grad is not None and torch.isfinite(model.gdm.out_proj.weight.grad).all()

    # Mutating padded input IDs must not change valid-position logits.
    model.eval()
    mutated = input_ids.clone()
    mutated[0, 7:] = (mutated[0, 7:] + 5) % (config.vocab_size - 1) + 1
    mutated[1, :2] = (mutated[1, :2] + 5) % (config.vocab_size - 1) + 1
    with torch.no_grad():
        logits_a = model(input_ids, attention_mask=attention_mask, deterministic_indexer=True).logits
        logits_b = model(mutated, attention_mask=attention_mask, deterministic_indexer=True).logits
        torch.testing.assert_close(logits_a[0, :7], logits_b[0, :7], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(logits_a[1, 2:], logits_b[1, 2:], atol=1e-5, rtol=1e-5)


def test_gdm_config_validation_top_k_expectation_and_json_roundtrip(micro_config: Qwen4Config, tmp_path: Path) -> None:
    # Default presets remain gdm_mode="none".
    assert micro_config.gdm_mode == "none"

    cfg = replace(micro_config, gdm_mode="gradient_delta", gdm_top_k_expectation=8, gdm_base_loss_weight=0.3)
    cfg_path = tmp_path / "gdm_config.json"
    cfg.save_json(cfg_path)
    assert Qwen4Config.load_json(cfg_path) == cfg

    model = Qwen4ForCausalLM(cfg)
    input_ids = torch.randint(1, cfg.vocab_size, (2, 8))
    out = model(input_ids, labels=input_ids, deterministic_indexer=True)
    assert out.loss is not None and torch.isfinite(out.loss)

    with pytest.raises(ValueError, match="gdm_base_loss_weight"):
        replace(micro_config, gdm_base_loss_weight=-0.1)
    with pytest.raises(ValueError, match="gdm_chunk_size"):
        replace(micro_config, gdm_chunk_size=0)
    with pytest.raises(ValueError, match="gdm_top_k_expectation"):
        replace(micro_config, gdm_top_k_expectation=0)
    with pytest.raises(ValueError, match="divisible"):
        replace(micro_config, gdm_mode="gradient_delta", gdm_num_key_heads=3, gdm_num_value_heads=4)
