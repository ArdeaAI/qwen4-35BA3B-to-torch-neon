"""Unit and integration tests for autoregressive generation and `uv run prompt` CLI."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from qwentorch.cli import prompt_main
from qwentorch.config import GenerateConfig, PretrainConfig, Qwen4Config
from qwentorch.data.tokenizer import CharTokenizer
from qwentorch.engine.generate import generate_from_run, generate_tokens, sample_next_token
from qwentorch.engine.pretrain import run_pretrain
from qwentorch.model.decoder import Qwen4DecoderLayer, Qwen4ForCausalLM


def test_sample_next_token_greedy_top_k_top_p_and_seed() -> None:
    logits = torch.tensor([-2.0, 0.5, 4.0, 3.8, -5.0])
    assert sample_next_token(logits, temperature=0.0) == 2
    assert sample_next_token(logits, temperature=2.0, top_k=1) == 2

    # Tight nucleus top_p should only ever sample from the dominant pair {2, 3}.
    gen = torch.Generator(device="cpu").manual_seed(99)
    drawn = {sample_next_token(logits, temperature=1.0, top_p=0.85, generator=gen) for _ in range(40)}
    assert drawn.issubset({2, 3})

    # Identical seeds produce identical draws.
    gen_a = torch.Generator(device="cpu").manual_seed(7)
    gen_b = torch.Generator(device="cpu").manual_seed(7)
    seq_a = [sample_next_token(logits, temperature=1.2, top_k=4, top_p=0.95, generator=gen_a) for _ in range(10)]
    seq_b = [sample_next_token(logits, temperature=1.2, top_k=4, top_p=0.95, generator=gen_b) for _ in range(10)]
    assert seq_a == seq_b

    with pytest.raises(ValueError, match="1D logits"):
        sample_next_token(logits.unsqueeze(0), temperature=0.0)


def test_cached_and_uncached_greedy_generation_match_exactly() -> None:
    tokenizer = CharTokenizer.from_text("abcdefghijklmnopqrstuvwxyz ")
    config = Qwen4Config.micro(vocab_size=tokenizer.vocab_size)
    model = Qwen4ForCausalLM(config)
    # Give PLE dilated conv non-zero weights so every cached branch is active during decode.
    layer_1 = model.model.layers[1]
    assert isinstance(layer_1, Qwen4DecoderLayer) and layer_1.ple is not None
    with torch.no_grad():
        layer_1.ple.conv1d.weight.normal_(mean=0.0, std=0.05)

    model.train()
    gen_cfg = GenerateConfig(max_new_tokens=14, temperature=0.0, top_k=None, top_p=1.0)

    streamed: list[str] = []
    cached = generate_tokens(
        model,
        tokenizer,
        "hello ",
        gen_cfg,
        use_cache=True,
        stop_on_eos=False,
        deterministic_indexer=True,
        on_token=streamed.append,
    )
    uncached = generate_tokens(
        model,
        tokenizer,
        "hello ",
        gen_cfg,
        use_cache=False,
        stop_on_eos=False,
        deterministic_indexer=True,
    )

    assert model.training is True
    assert cached.generated_token_ids == uncached.generated_token_ids
    assert len(cached.generated_token_ids) == 14
    assert "".join(streamed) == cached.completion
    assert cached.full_text == "hello " + cached.completion


def test_generation_stops_on_eos_and_guards_prompt_length() -> None:
    tokenizer = CharTokenizer.from_text("abcd")
    config = replace(Qwen4Config.micro(vocab_size=tokenizer.vocab_size), max_position_embeddings=8)
    model = Qwen4ForCausalLM(config)

    # Bias lm_head so token 0 (EOS) always wins greedy decoding.
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.weight[tokenizer.eos_token_id].fill_(10.0)
        # Ensure non-zero hidden states produce a positive logit for EOS.
        model.model.embed_tokens.weight.fill_(0.5)

    gen_cfg = GenerateConfig(max_new_tokens=10, temperature=0.0)
    # Even with empty prompt (seeded with BOS), EOS stops immediately.
    result = generate_tokens(model, tokenizer, "", gen_cfg, stop_on_eos=True)
    assert result.prompt_token_ids == (tokenizer.bos_token_id,)
    assert result.stopped_on_eos is True
    assert result.generated_token_ids == ()

    with pytest.raises(ValueError, match="max_position_embeddings"):
        generate_tokens(model, tokenizer, "abcdabcd", gen_cfg)


def test_prompt_cli_loads_latest_run_and_handles_missing_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)

    # No runs yet -> clean exit code 1 with zero stdout pollution.
    code_missing = prompt_main(["hello", "--device", "cpu"])
    captured = capsys.readouterr()
    assert code_missing == 1
    assert captured.out == ""
    assert "No saved runs found" in captured.err

    # Train a tiny snapshot, then prompt both via API and via `prompt_main`.
    corpus = tmp_path / "datasets" / "tiny.txt"
    corpus.parent.mkdir(parents=True, exist_ok=True)
    corpus.write_text("alpha beta gamma delta!\n" * 40, encoding="utf-8")

    pretrain_res = run_pretrain(
        PretrainConfig(
            preset="micro",
            tokenizer="char",
            dataset_path=corpus,
            slug="prompt-smoke",
            max_steps=4,
            batch_size=2,
            sequence_length=16,
            eval_interval=4,
            save_interval=4,
            device="cpu",
        ),
        models_root=tmp_path / "models",
        results_root=tmp_path / "results",
        eval_batches=1,
    )

    api_res = generate_from_run(
        "alpha ",
        GenerateConfig(max_new_tokens=8, temperature=0.0, device="cpu"),
        run_id=pretrain_res.run_paths.run_id,
        models_root=tmp_path / "models",
        results_root=tmp_path / "results",
    )
    assert api_res.run_id == pretrain_res.run_paths.run_id
    assert api_res.full_text.startswith("alpha ")

    code_ok = prompt_main(["alpha ", "--max-tokens", "8", "--temperature", "0.0", "--top-k", "0", "--device", "cpu"])
    captured_ok = capsys.readouterr()
    assert code_ok == 0
    assert captured_ok.out.strip().startswith("alpha")
    assert pretrain_res.run_paths.run_id in captured_ok.err


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS backend not available")
def test_cached_generation_runs_on_mps() -> None:
    tokenizer = CharTokenizer.from_text("qwen4 torch mps test ")
    config = Qwen4Config.micro(vocab_size=tokenizer.vocab_size)
    model = Qwen4ForCausalLM(config).to("mps")

    res = generate_tokens(
        model,
        tokenizer,
        "qwen4 ",
        GenerateConfig(max_new_tokens=10, temperature=0.8, top_k=5, seed=42, device="mps"),
        stop_on_eos=False,
    )
    assert len(res.generated_token_ids) == 10
    assert res.full_text.startswith("qwen4 ")
