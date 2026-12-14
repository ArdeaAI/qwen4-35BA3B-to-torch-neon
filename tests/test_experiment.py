"""Tests for baseline preservation, diagnostic probes, and controlled experiment wiring."""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from qwentorch.cli import build_train_parser
from qwentorch.config import ModelPreset, PretrainConfig, Qwen4Config
from qwentorch.experiment import (
    ExperimentConfig,
    build_experiment_parser,
    build_falsification_verdict,
    build_overwrite_probe_episodes,
    build_repetition_probe_episodes,
    estimate_active_flops_per_token,
    interpolate_val_ce_at_time,
    run_experiment,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_baseline_defaults_and_experiment_cli_validation() -> None:
    train_args = build_train_parser().parse_args([])
    assert train_args.gdm_mode == "none"
    assert PretrainConfig().gdm_mode == "none"

    for preset in ("micro", "tiny", "small", "qwen4-35b-a3b"):
        preset_typed: ModelPreset = preset
        cfg = Qwen4Config.from_preset(preset_typed)
        assert cfg.gdm_mode == "none"

    exp_parser = build_experiment_parser()
    defaults = exp_parser.parse_args([])
    assert defaults.preset == "tiny"
    assert defaults.steps == 400
    assert defaults.seeds == (42, 43, 44)
    assert exp_parser.parse_args(["--seeds", "1,2,3"]).seeds == (1, 2, 3)

    with pytest.raises(SystemExit) as exc_steps:
        exp_parser.parse_args(["--steps", "0"])
    assert exc_steps.value.code == 2

    with pytest.raises(SystemExit) as exc_seeds:
        exp_parser.parse_args(["--seeds", "42,abc"])
    assert exc_seeds.value.code == 2


def test_probe_builders_produce_exact_lengths_and_distinct_targets() -> None:
    val_tokens = torch.tensor([(idx * 5 + 2) % 30 + 1 for idx in range(400)], dtype=torch.long)

    rep = build_repetition_probe_episodes(val_tokens, episode_len=128, num_episodes=4, eos_token_id=0, seed=11)
    assert rep.input_ids.shape == (4, 128)
    assert len(rep.occurrence_target_positions) == len(rep.occurrence_end_indices)
    assert len(rep.occurrence_target_positions) >= 3
    for positions, end_idx in zip(rep.occurrence_target_positions, rep.occurrence_end_indices, strict=True):
        assert len(positions) == rep.pattern_len
        assert positions[-1] + 1 == end_idx
        assert positions[0] >= rep.pattern_len

    over = build_overwrite_probe_episodes(val_tokens, episode_len=128, num_episodes=4, eos_token_id=0, seed=13)
    assert over.input_ids.shape == (4, 128)
    assert over.stale_target_a_ids.shape == (4, over.pattern_len)
    assert len(over.phase1_target_positions) >= 2
    assert len(over.phase2_target_positions) >= 2
    # Phase 2 target B first token must differ from stale Phase 1 target A first token.
    p2_first_pos = over.phase2_target_positions[0][0]
    assert not torch.equal(over.input_ids[:, p2_first_pos], over.stale_target_a_ids[:, 0])


def test_interpolate_val_ce_at_time_and_active_flops_accounting(micro_config: Qwen4Config) -> None:
    records = [
        {"step": 1, "elapsed_sec": 1.0, "val_ce_loss": 4.0},
        {"step": 5, "elapsed_sec": 3.0, "val_ce_loss": 2.0},
        {"step": 10, "elapsed_sec": 7.0, "val_ce_loss": 1.0},
    ]
    assert interpolate_val_ce_at_time(records, 0.5) == pytest.approx(4.0)
    assert interpolate_val_ce_at_time(records, 2.0) == pytest.approx(3.0)
    assert interpolate_val_ce_at_time(records, 5.0) == pytest.approx(1.5)
    assert interpolate_val_ce_at_time(records, 10.0) == pytest.approx(1.0)

    base_flops = estimate_active_flops_per_token(micro_config, sequence_length=32)
    tok_flops = estimate_active_flops_per_token(replace(micro_config, gdm_mode="token_delta"), sequence_length=32)
    add_flops = estimate_active_flops_per_token(replace(micro_config, gdm_mode="gradient_additive"), sequence_length=32)
    delta_flops = estimate_active_flops_per_token(replace(micro_config, gdm_mode="gradient_delta"), sequence_length=32)

    assert base_flops["gdm_flops_per_token"] == 0
    assert tok_flops["gdm_flops_per_token"] > 0
    assert delta_flops["gdm_flops_per_token"] > add_flops["gdm_flops_per_token"] > 0
    assert delta_flops["total_flops_per_token"] > base_flops["total_flops_per_token"]


def test_falsification_verdict_distinguishes_supported_and_refuted_outcomes() -> None:
    agg = {"baseline": {}, "token_delta": {}, "gradient_additive": {}, "gradient_delta": {}}

    supported_deltas = {
        "gradient_delta_minus_baseline": {
            "val_ce_train_len": {"mean": -0.05, "std": 0.01, "improved_seeds": 3, "total_seeds": 3},
            "val_ce_matched_time": {"mean": -0.03, "std": 0.01, "improved_seeds": 3, "total_seeds": 3},
        },
        "gradient_delta_minus_token_delta": {
            "val_ce_train_len": {"mean": -0.04, "std": 0.01, "improved_seeds": 3, "total_seeds": 3},
        },
        "gradient_delta_minus_gradient_additive": {
            "val_ce_train_len": {"mean": -0.02, "std": 0.01, "improved_seeds": 3, "total_seeds": 3},
            "repetition_late_ce": {"mean": -0.30, "std": 0.05, "improved_seeds": 3, "total_seeds": 3},
            "overwrite_recovery_ce": {"mean": -0.45, "std": 0.08, "improved_seeds": 3, "total_seeds": 3},
            "repetition_state_norm_growth": {"mean": -2.10, "std": 0.20, "improved_seeds": 3, "total_seeds": 3},
        },
    }
    verdict_ok = build_falsification_verdict(agg, supported_deltas)
    assert verdict_ok["overall"] == "SUPPORTED"

    refuted_deltas = {
        "gradient_delta_minus_baseline": {
            "val_ce_train_len": {"mean": +0.04, "std": 0.01, "improved_seeds": 0, "total_seeds": 3},
            "val_ce_matched_time": {"mean": +0.06, "std": 0.01, "improved_seeds": 0, "total_seeds": 3},
        },
        "gradient_delta_minus_token_delta": {
            "val_ce_train_len": {"mean": +0.02, "std": 0.01, "improved_seeds": 0, "total_seeds": 3},
        },
        "gradient_delta_minus_gradient_additive": {
            "val_ce_train_len": {"mean": +0.01, "std": 0.01, "improved_seeds": 1, "total_seeds": 3},
            "repetition_late_ce": {"mean": +0.05, "std": 0.02, "improved_seeds": 0, "total_seeds": 3},
            "overwrite_recovery_ce": {"mean": +0.08, "std": 0.03, "improved_seeds": 0, "total_seeds": 3},
            "repetition_state_norm_growth": {"mean": +0.10, "std": 0.05, "improved_seeds": 0, "total_seeds": 3},
        },
    }
    verdict_bad = build_falsification_verdict(agg, refuted_deltas)
    assert verdict_bad["overall"] == "REFUTED_AT_THIS_SCALE"


def test_experiment_end_to_end_wiring_runs_all_four_arms_and_writes_artifacts(tmp_path: Path) -> None:
    datasets_root = tmp_path / "datasets"
    results_root = tmp_path / "results"
    datasets_root.mkdir(parents=True, exist_ok=True)
    corpus = datasets_root / "mini_study.txt"
    corpus.write_text(
        ("First Citizen: Before we proceed any further, hear me speak!\nSecond Citizen: Speak, speak, we know thy mind.\n") * 40,
        encoding="utf-8",
    )

    cfg = ExperimentConfig(
        preset="micro",
        tokenizer="char",
        dataset_path=corpus,
        slug="gdm-wiring",
        max_steps=4,
        batch_size=2,
        sequence_length=24,
        extrapolation_length=48,
        learning_rate=1e-3,
        min_learning_rate=2e-4,
        warmup_steps=1,
        eval_interval=2,
        seeds=(7,),
        eval_batches=1,
        extrapolation_batches=1,
        num_probe_episodes=2,
        device="cpu",
    )
    result = run_experiment(cfg, results_root=results_root, datasets_root=datasets_root)

    assert result.settings_path.exists()
    assert result.measurements_path.exists()
    assert result.summary_path.exists()
    assert len(result.plot_paths) == 2
    for plot_path in result.plot_paths:
        assert plot_path.exists() and plot_path.read_bytes().startswith(PNG_MAGIC)

    # Measurements must be valid strict JSON (no NaN) with exact parameter parity across GDM arms.
    raw_json = result.measurements_path.read_text(encoding="utf-8")
    assert "NaN" not in raw_json
    measurements = json.loads(raw_json)
    assert len(measurements["per_run"]) == 4

    agg = measurements["aggregate"]
    assert agg["baseline"]["gdm_params"] == 0
    assert agg["token_delta"]["gdm_params"] == agg["gradient_additive"]["gdm_params"] == agg["gradient_delta"]["gdm_params"] > 0
    assert agg["token_delta"]["total_params"] == agg["gradient_additive"]["total_params"] == agg["gradient_delta"]["total_params"]
    assert agg["baseline"]["repetition_state_norm_growth"] is None
    assert agg["gradient_delta"]["repetition_state_norm_growth"] is not None
    assert math.isfinite(float(agg["gradient_delta"]["val_ce_train_len"]["mean"]))

    summary_text = result.summary_path.read_text(encoding="utf-8")
    assert "Falsification Verdict:" in summary_text
    assert "`gradient_delta`" in summary_text
    assert "`gradient_additive`" in summary_text
    assert "`token_delta`" in summary_text
