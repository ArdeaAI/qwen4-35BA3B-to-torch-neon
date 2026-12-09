"""End-to-end tests for Qwen4ForCausalLM, hybrid cache parity, MTP, and 35B-A3B meta topology."""

import pytest
import torch

from qwentorch.config import Qwen4Config
from qwentorch.model.cache import Qwen4HybridCache
from qwentorch.model.decoder import Qwen4DecoderLayer, Qwen4ForCausalLM


def test_causal_lm_forward_backward_losses_and_causality(micro_config: Qwen4Config) -> None:
    model = Qwen4ForCausalLM(micro_config)
    batch_size, seq_len = 2, 12
    input_ids = torch.randint(1, micro_config.vocab_size, (batch_size, seq_len))

    out = model(input_ids, labels=input_ids, deterministic_indexer=True)
    assert out.logits.shape == (batch_size, seq_len, micro_config.vocab_size)
    assert out.loss is not None and out.ce_loss is not None and out.aux_loss is not None
    assert out.mtp_loss is None
    assert len(out.router_logits) == micro_config.num_hidden_layers
    torch.testing.assert_close(out.loss, out.ce_loss + micro_config.router_aux_loss_coef * out.aux_loss)

    out.loss.backward()
    assert model.model.embed_tokens.weight.grad is not None
    assert model.lm_head.weight.grad is not None
    assert model.model.hyper_connection_mixer.input_mix_weight_down.weight.grad is not None
    layer_0 = model.model.layers[0]
    layer_1 = model.model.layers[1]
    layer_3 = model.model.layers[3]
    assert isinstance(layer_0, Qwen4DecoderLayer) and layer_0.linear_attn is not None
    assert isinstance(layer_1, Qwen4DecoderLayer) and layer_1.ple is not None
    assert isinstance(layer_3, Qwen4DecoderLayer) and layer_3.self_attn is not None
    assert layer_0.linear_attn.A_log.grad is not None
    assert layer_1.ple.ple_embedding.ngram_embedding.weight.grad is not None
    assert layer_3.self_attn.q_proj.weight.grad is not None

    # Strict causality across the full hybrid stack: future token edits cannot change earlier logits.
    model.eval()
    with torch.no_grad():
        perturbed = input_ids.clone()
        perturbed[:, 6:] = (perturbed[:, 6:] + 3) % (micro_config.vocab_size - 1) + 1
        logits_base = model(input_ids, deterministic_indexer=True).logits
        logits_pert = model(perturbed, deterministic_indexer=True).logits
        torch.testing.assert_close(logits_base[:, :6, :], logits_pert[:, :6, :], atol=1e-5, rtol=1e-5)
        assert not torch.allclose(logits_base[:, 6:, :], logits_pert[:, 6:, :])


def test_causal_lm_mtp_head_computes_auxiliary_loss_and_gradients() -> None:
    base_dict = Qwen4Config.micro().to_dict()
    base_dict["mtp_num_hidden_layers"] = 1
    config = Qwen4Config.from_dict(base_dict)

    model = Qwen4ForCausalLM(config, mtp_loss_weight=0.25)
    assert len(model.mtp_layers) == 1
    input_ids = torch.randint(1, config.vocab_size, (2, 10))
    out = model(input_ids, labels=input_ids, deterministic_indexer=True)

    assert out.loss is not None and out.ce_loss is not None and out.aux_loss is not None and out.mtp_loss is not None
    expected_total = out.ce_loss + config.router_aux_loss_coef * out.aux_loss + 0.25 * out.mtp_loss
    torch.testing.assert_close(out.loss, expected_total)

    out.loss.backward()
    mtp_params_with_grad = [p for p in model.mtp_layers.parameters() if p.grad is not None]
    assert len(mtp_params_with_grad) > 0


def test_causal_lm_hybrid_cache_matches_full_forward(micro_config: Qwen4Config) -> None:
    model = Qwen4ForCausalLM(micro_config)
    # Give PLE dilated conv non-zero weights to test every cached branch simultaneously.
    layer_1 = model.model.layers[1]
    assert isinstance(layer_1, Qwen4DecoderLayer) and layer_1.ple is not None
    with torch.no_grad():
        layer_1.ple.conv1d.weight.normal_(mean=0.0, std=0.05)

    model.eval()
    batch_size, seq_len = 2, 15  # Exceeds QSA budget=8 and crosses GDN + PLE history windows.
    input_ids = torch.randint(1, micro_config.vocab_size, (batch_size, seq_len))

    with torch.no_grad():
        full_logits = model(input_ids, deterministic_indexer=True).logits

        cache = Qwen4HybridCache()
        prefill_out = model(input_ids[:, :5], cache=cache, use_cache=True, deterministic_indexer=True)
        assert cache.seen_tokens == 5
        chunks = [prefill_out.logits]
        for step in range(5, seq_len):
            step_out = model(input_ids[:, step : step + 1], cache=cache, use_cache=True, deterministic_indexer=True)
            chunks.append(step_out.logits)
        assert cache.seen_tokens == seq_len

        stepped_logits = torch.cat(chunks, dim=1)
        torch.testing.assert_close(stepped_logits, full_logits, atol=1e-4, rtol=1e-4)


def test_causal_lm_padded_batch_stays_finite(micro_config: Qwen4Config) -> None:
    model = Qwen4ForCausalLM(micro_config)
    input_ids = torch.randint(1, micro_config.vocab_size, (2, 10))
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
    assert model.lm_head.weight.grad is not None and torch.isfinite(model.lm_head.weight.grad).all()


def test_qwen4_35b_a3b_meta_device_topology_and_parameter_breakdown() -> None:
    config = Qwen4Config.qwen4_35b_a3b()
    with torch.device("meta"):
        model = Qwen4ForCausalLM(config)

    assert len(model.model.layers) == 40
    linear_layers = [layer for layer in model.model.layers if isinstance(layer, Qwen4DecoderLayer) and layer.linear_attn is not None]
    full_layers = [layer for layer in model.model.layers if isinstance(layer, Qwen4DecoderLayer) and layer.self_attn is not None]
    ple_layers = [idx + 1 for idx, layer in enumerate(model.model.layers) if isinstance(layer, Qwen4DecoderLayer) and layer.ple is not None]

    assert len(linear_layers) == 30
    assert len(full_layers) == 10
    assert ple_layers == [2]
    assert len(model.mtp_layers) == 1

    breakdown = model.parameter_breakdown()
    # Reference Qwen4-35B-A3B text decoder: ~34-36B base params + ~20.5B PLE n-gram table + ~0.8-1.0B MTP layer.
    assert 33_000_000_000 <= breakdown["base_without_ple_and_mtp"] <= 36_000_000_000
    assert 20_000_000_000 <= breakdown["ple_ngram_table"] <= 21_500_000_000
    assert breakdown["mtp"] > 800_000_000
    assert breakdown["total"] == sum(v for k, v in breakdown.items() if k not in ("base_without_ple_and_mtp", "total"))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS backend not available")
def test_causal_lm_end_to_end_forward_backward_on_mps(micro_config: Qwen4Config) -> None:
    device = torch.device("mps")
    model = Qwen4ForCausalLM(micro_config).to(device)
    input_ids = torch.randint(1, micro_config.vocab_size, (2, 12), device=device)

    out = model(input_ids, labels=input_ids, deterministic_indexer=True)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert model.lm_head.weight.grad is not None and torch.isfinite(model.lm_head.weight.grad).all()
