"""Tests for configuration validation, run path management, and CLI plumbing."""

from datetime import datetime
from pathlib import Path

import pytest

from qwentorch.cli import build_posttrain_parser, build_train_parser
from qwentorch.config import (
    GenerateConfig,
    ModelPreset,
    PostTrainConfig,
    PretrainConfig,
    Qwen4Config,
    build_hybrid_layer_types,
    parse_positive_steps,
)
from qwentorch.runs import (
    create_run_paths,
    latest_run,
    list_runs,
    make_run_id,
    resolve_run_paths,
    sanitize_slug,
    validate_run_id,
)


def test_qwen4_35b_a3b_reference_topology() -> None:
    config = Qwen4Config.qwen4_35b_a3b()
    assert config.num_hidden_layers == 40
    assert config.num_linear_layers == 30
    assert config.num_full_layers == 10
    assert config.layer_types[:4] == ("linear_attention", "linear_attention", "linear_attention", "full_attention")
    assert config.layer_types[-1] == "full_attention"
    assert config.rotary_dim == 64
    assert config.hyper_hidden_size == 8192
    assert config.num_key_value_groups == 8
    assert config.linear_value_groups == 2
    assert config.ple_ngram_heads == 16
    assert config.ple_head_dim == 128
    assert config.num_experts == 256
    assert config.num_experts_per_tok == 8


@pytest.mark.parametrize("preset", ["qwen4-35b-a3b", "small", "tiny", "micro"])
def test_preset_json_round_trip(preset: ModelPreset, tmp_path: Path) -> None:
    config = Qwen4Config.from_preset(preset)
    config_file = tmp_path / f"{preset}.json"
    config.save_json(config_file)
    reloaded = Qwen4Config.load_json(config_file)
    assert reloaded == config


def test_from_preset_rejects_vocab_override_for_reference() -> None:
    with pytest.raises(ValueError, match="vocab_size override"):
        Qwen4Config.from_preset("qwen4-35b-a3b", vocab_size=1024)


def test_build_hybrid_layer_types_rejects_non_positive() -> None:
    with pytest.raises(ValueError, match="num_hidden_layers"):
        build_hybrid_layer_types(0, 4)
    with pytest.raises(ValueError, match="full_attention_interval"):
        build_hybrid_layer_types(4, 0)


@pytest.mark.parametrize(
    ("overrides", "error_pattern"),
    [
        ({"num_attention_heads": 5, "num_key_value_heads": 2}, "divisible"),
        ({"indexer_kv_heads": 2}, "indexer_kv_heads"),
        ({"indexer_head_dim": 4}, "indexer_head_dim"),
        ({"indexer_budget": 1, "indexer_compress_ratio": 2}, "indexer_budget"),
        ({"mrope_section": (1, 1, 1)}, "mrope_section"),
        ({"head_dim": 6, "partial_rotary_factor": 0.5, "mrope_section": None}, "even"),
        ({"num_experts": 4, "num_experts_per_tok": 5}, "num_experts_per_tok"),
        ({"ple_layer_ids": (5,)}, "out of range"),
        ({"ple_layer_ids": (2, 2)}, "duplicates"),
        ({"ple_embed_dim": 30}, "ple_embed_dim"),
        ({"linear_num_key_heads": 3, "linear_num_value_heads": 4}, "linear_num_value_heads"),
    ],
)
def test_qwen4_config_rejects_invalid_geometry(overrides: dict[str, object], error_pattern: str) -> None:
    base = Qwen4Config.micro().to_dict()
    base.update(overrides)
    with pytest.raises(ValueError, match=error_pattern):
        Qwen4Config.from_dict(base)


def test_runtime_config_validation() -> None:
    assert PretrainConfig().max_steps == 200
    assert PostTrainConfig().stage == "sft"
    assert PostTrainConfig().max_steps == 100
    assert PostTrainConfig(stage="dpo").max_steps == 100
    assert GenerateConfig().temperature == 0.8

    with pytest.raises(ValueError, match="max_steps"):
        PretrainConfig(max_steps=0)
    with pytest.raises(ValueError, match="max_steps"):
        PretrainConfig(max_steps=-5)
    with pytest.raises(ValueError, match="max_steps"):
        PretrainConfig(max_steps=True)
    with pytest.raises(ValueError, match="max_steps"):
        PostTrainConfig(stage="sft", max_steps=0)
    with pytest.raises(ValueError, match="max_steps"):
        PostTrainConfig(stage="dpo", max_steps=-3)
    with pytest.raises(ValueError, match="max_steps"):
        PostTrainConfig(stage="dpo", max_steps=False)
    with pytest.raises(ValueError, match="min_learning_rate"):
        PretrainConfig(learning_rate=1e-4, min_learning_rate=1e-3)
    with pytest.raises(ValueError, match="dpo_beta"):
        PostTrainConfig(dpo_beta=0.0)
    with pytest.raises(ValueError, match="top_p"):
        GenerateConfig(top_p=0.0)
    with pytest.raises(ValueError, match="temperature"):
        GenerateConfig(temperature=-0.1)


@pytest.mark.parametrize(("raw", "expected"), [("1", 1), ("37", 37), (" 200 ", 200), ("037", 37)])
def test_parse_positive_steps_accepts_positive_integers(raw: str, expected: int) -> None:
    assert parse_positive_steps(raw) == expected


@pytest.mark.parametrize("bad", ["", "   ", "0", "00", "-1", "-37", "3.5", "abc", "1e2", "1_000", "+37", "37 steps"])
def test_parse_positive_steps_rejects_invalid_values(bad: str) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        parse_positive_steps(bad)


def test_cli_parsers_preserve_defaults_and_validate_steps() -> None:
    train_parser = build_train_parser()
    default_train = train_parser.parse_args([])
    assert default_train.steps == 200
    assert default_train.preset == "tiny"
    assert default_train.tokenizer == "char"
    assert train_parser.parse_args(["--steps", "37"]).steps == 37

    post_parser = build_posttrain_parser()
    default_sft = post_parser.parse_args([])
    assert default_sft.stage == "sft"
    assert default_sft.steps == 100
    default_dpo = post_parser.parse_args(["--stage", "dpo"])
    assert default_dpo.stage == "dpo"
    assert default_dpo.steps == 100
    assert post_parser.parse_args(["--stage", "sft", "--steps", "37"]).steps == 37
    assert post_parser.parse_args(["--stage", "dpo", "--steps", "37"]).steps == 37

    for bad in ("0", "-5", "abc", "3.5", ""):
        with pytest.raises(SystemExit) as exc_train:
            train_parser.parse_args(["--steps", bad])
        assert exc_train.value.code == 2

        for stage in ("sft", "dpo"):
            with pytest.raises(SystemExit) as exc_post:
                post_parser.parse_args(["--stage", stage, "--steps", bad])
            assert exc_post.value.code == 2


def test_slug_and_run_id_formatting() -> None:
    assert sanitize_slug("  Tiny Shakespeare v1! ") == "tiny-shakespeare-v1"
    with pytest.raises(ValueError, match="alphanumeric"):
        sanitize_slug("   ---   ")

    moment = datetime(2026, 12, 9, 2, 30, 45)
    run_id = make_run_id("Base Run #1", timestamp=moment)
    assert run_id == "20261209_023045-base-run-1"
    assert validate_run_id(run_id) == run_id


@pytest.mark.parametrize("bad_id", ["../escape", "20261209-missing-time", "20261209_023045-", "20261209_023045-Upper"])
def test_validate_run_id_rejects_malformed_or_traversal(bad_id: str) -> None:
    with pytest.raises(ValueError, match="Invalid run_id"):
        validate_run_id(bad_id)


def test_create_list_and_latest_runs(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    results_root = tmp_path / "results"

    assert list_runs(models_root=models_root, results_root=results_root) == []
    assert latest_run(models_root=models_root, results_root=results_root) is None

    first = create_run_paths(
        "first-run",
        models_root=models_root,
        results_root=results_root,
        timestamp=datetime(2026, 12, 9, 1, 0, 0),
    )
    second = create_run_paths(
        "second-run",
        models_root=models_root,
        results_root=results_root,
        timestamp=datetime(2026, 12, 9, 2, 0, 0),
    )
    (models_root / "not-a-run-dir").mkdir()

    assert first.model_dir.is_dir()
    assert first.results_dir.is_dir()
    assert first.config_path == first.model_dir / "config.json"
    assert first.metrics_path == first.results_dir / "metrics.jsonl"

    with pytest.raises(FileExistsError):
        create_run_paths(
            "first-run",
            models_root=models_root,
            results_root=results_root,
            timestamp=datetime(2026, 12, 9, 1, 0, 0),
        )

    runs = list_runs(models_root=models_root, results_root=results_root)
    assert [run.run_id for run in runs] == [second.run_id, first.run_id]
    assert latest_run(models_root=models_root, results_root=results_root) == second
    assert resolve_run_paths(first.run_id, models_root=models_root, results_root=results_root) == first
