"""Integration and unit tests for pre-training, snapshots, and `uv run train` CLI."""

import json
import threading
from pathlib import Path

import pytest
import torch

from qwentorch.cli import train_main
from qwentorch.config import PretrainConfig
from qwentorch.engine.device import resolve_device
from qwentorch.engine.pretrain import (
    PretrainStepMetrics,
    compute_cosine_lr,
    load_checkpoint,
    run_pretrain,
)
from qwentorch.runs import list_runs
from qwentorch.viz.plots import load_metrics_jsonl


def test_resolve_device_and_cosine_lr_schedule() -> None:
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device("auto").type in ("cpu", "mps", "cuda")
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("tpu")

    # Warmup linearly ramps to peak, then cosine decays to floor.
    assert compute_cosine_lr(1, max_steps=10, warmup_steps=2, learning_rate=1e-3, min_learning_rate=1e-4) == pytest.approx(5e-4)
    assert compute_cosine_lr(2, max_steps=10, warmup_steps=2, learning_rate=1e-3, min_learning_rate=1e-4) == pytest.approx(1e-3)
    assert compute_cosine_lr(6, max_steps=10, warmup_steps=2, learning_rate=1e-3, min_learning_rate=1e-4) == pytest.approx(5.5e-4)
    assert compute_cosine_lr(10, max_steps=10, warmup_steps=2, learning_rate=1e-3, min_learning_rate=1e-4) == pytest.approx(1e-4)


def test_pretrain_overfits_tiny_corpus_saves_snapshots_and_renders_plots(tmp_path: Path) -> None:
    corpus_file = tmp_path / "datasets" / "pattern.txt"
    corpus_file.parent.mkdir(parents=True, exist_ok=True)
    # Periodic structured pattern so a micro Qwen4 model can visibly learn next-token structure in ~40 steps.
    corpus_file.write_text("alpha beta gamma delta epsilon!\n" * 60, encoding="utf-8")

    models_root = tmp_path / "models"
    results_root = tmp_path / "results"
    recorded: list[PretrainStepMetrics] = []

    config = PretrainConfig(
        preset="micro",
        tokenizer="char",
        dataset_path=corpus_file,
        slug="overfit-smoke",
        max_steps=60,
        batch_size=4,
        sequence_length=24,
        learning_rate=6e-3,
        min_learning_rate=6e-4,
        warmup_steps=5,
        eval_interval=30,
        save_interval=30,
        seed=123,
        device="cpu",
    )
    result = run_pretrain(
        config,
        models_root=models_root,
        results_root=results_root,
        eval_batches=2,
        on_step=recorded.append,
    )

    assert result.final_step == 60
    assert len(recorded) == 60
    assert result.final_val_ce_loss is not None
    assert recorded[0].val_ce_loss is not None
    # Verify actual learning on both train and validation splits.
    assert result.final_ce_loss < recorded[0].ce_loss * 0.5
    assert result.final_val_ce_loss < recorded[0].val_ce_loss * 0.5

    # Verify timestamped run artifacts in both models/ and results/.
    assert result.run_paths.config_path.exists()
    assert result.run_paths.tokenizer_path.exists()
    assert result.run_paths.checkpoint_path.exists()
    assert result.run_paths.metrics_path.exists()
    assert result.run_paths.summary_path.exists()
    assert len(result.plot_paths) == 3
    for plot_path in result.plot_paths:
        assert plot_path.exists() and plot_path.read_bytes().startswith(b"\x89PNG")

    jsonl_rows = load_metrics_jsonl(result.run_paths.metrics_path)
    assert len(jsonl_rows) == 60
    summary = json.loads(result.run_paths.summary_path.read_text(encoding="utf-8"))
    assert summary["run_id"] == result.run_paths.run_id
    assert summary["final_step"] == 60

    # Verify checkpoint reload produces valid logits and matches saved metadata.
    reloaded_model, reloaded_config, reloaded_tok, metadata = load_checkpoint(result.run_paths, device="cpu")
    assert reloaded_config == result.model_config
    assert metadata["step"] == 60
    assert metadata["stage"] == "pretrain"
    sample_ids = torch.tensor([reloaded_tok.encode("alpha beta ")], dtype=torch.long)
    reloaded_model.eval()
    with torch.no_grad():
        logits = reloaded_model(sample_ids, deterministic_indexer=True).logits
    assert logits.shape == (1, sample_ids.shape[1], reloaded_tok.vocab_size)
    assert torch.isfinite(logits).all()


def test_pretrain_respects_cooperative_stop_event(tmp_path: Path) -> None:
    corpus_file = tmp_path / "mini.txt"
    corpus_file.write_text("abcdefg hijklmnop qrstuvwxyz\n" * 40, encoding="utf-8")

    stop_event = threading.Event()

    def _stop_after_three(metrics: PretrainStepMetrics) -> None:
        if metrics.step >= 3:
            stop_event.set()

    config = PretrainConfig(
        preset="micro",
        tokenizer="char",
        dataset_path=corpus_file,
        slug="early-stop",
        max_steps=20,
        batch_size=2,
        sequence_length=16,
        eval_interval=10,
        save_interval=10,
        device="cpu",
    )
    result = run_pretrain(
        config,
        models_root=tmp_path / "models",
        results_root=tmp_path / "results",
        eval_batches=1,
        on_step=_stop_after_three,
        stop_event=stop_event,
    )
    assert result.final_step == 3
    assert result.run_paths.checkpoint_path.exists()
    assert len(result.plot_paths) == 3


def test_train_cli_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(tmp_path)
    dataset_path = tmp_path / "datasets" / "tiny.txt"
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_path.write_text("qwen four torch educational corpus\n" * 50, encoding="utf-8")

    exit_code = train_main(
        [
            "--preset",
            "micro",
            "--tokenizer",
            "char",
            "--dataset",
            str(dataset_path),
            "--slug",
            "cli-smoke",
            "--steps",
            "3",
            "--batch-size",
            "2",
            "--seq-len",
            "16",
            "--device",
            "cpu",
        ]
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "Saved snapshot:" in stdout
    assert "Saved results:" in stdout

    runs = list_runs(models_root=tmp_path / "models", results_root=tmp_path / "results")
    assert len(runs) == 1
    assert runs[0].run_id.endswith("-cli-smoke")
    assert runs[0].checkpoint_path.exists()
    assert (runs[0].results_dir / "loss_and_perplexity.png").exists()


@pytest.mark.parametrize(
    ("scenario", "corpus_repeats", "batch_size", "seq_len"),
    [
        ("short_dataset_wraps_past_traversal", 8, 4, 16),
        ("long_dataset_stops_mid_epoch", 400, 2, 16),
    ],
)
def test_pretrain_executes_exact_off_menu_optimizer_updates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    corpus_repeats: int,
    batch_size: int,
    seq_len: int,
) -> None:
    corpus_file = tmp_path / f"{scenario}.txt"
    corpus_file.write_text("alpha beta gamma delta epsilon!\n" * corpus_repeats, encoding="utf-8")

    optimizer_updates = 0
    original_step = torch.optim.AdamW.step

    def _counted_step(self: torch.optim.AdamW, closure=None):  # type: ignore[no-untyped-def]
        nonlocal optimizer_updates
        optimizer_updates += 1
        return original_step(self, closure)

    monkeypatch.setattr(torch.optim.AdamW, "step", _counted_step)

    recorded: list[PretrainStepMetrics] = []
    config = PretrainConfig(
        preset="micro",
        tokenizer="char",
        dataset_path=corpus_file,
        slug=f"steps-37-{scenario}",
        max_steps=37,
        batch_size=batch_size,
        sequence_length=seq_len,
        eval_interval=25,
        save_interval=50,
        seed=7,
        device="cpu",
    )
    result = run_pretrain(
        config,
        models_root=tmp_path / "models",
        results_root=tmp_path / "results",
        eval_batches=1,
        on_step=recorded.append,
    )

    assert optimizer_updates == 37
    assert result.final_step == 37
    assert [m.step for m in recorded] == list(range(1, 38))

    jsonl_rows = load_metrics_jsonl(result.run_paths.metrics_path)
    assert len(jsonl_rows) == 37
    assert jsonl_rows[-1]["step"] == 37

    summary = json.loads(result.run_paths.summary_path.read_text(encoding="utf-8"))
    assert summary["final_step"] == 37

    _, _, _, metadata = load_checkpoint(result.run_paths, device="cpu")
    assert metadata["step"] == 37
    raw_payload = torch.load(result.run_paths.checkpoint_path, map_location="cpu", weights_only=True)
    opt_steps = [int(state["step"].item()) for state in raw_payload["optimizer_state_dict"]["state"].values() if "step" in state]
    assert opt_steps and all(step == 37 for step in opt_steps)


def test_train_cli_off_menu_steps_output_and_invalid_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    dataset_path = tmp_path / "datasets" / "tiny.txt"
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_path.write_text("qwen four torch educational corpus\n" * 12, encoding="utf-8")

    # Invalid step counts fail before creating any run artifacts.
    for bad_steps in ("0", "-5", "abc", "3.5"):
        with pytest.raises(SystemExit) as exc:
            train_main(["--preset", "micro", "--dataset", str(dataset_path), "--steps", bad_steps, "--device", "cpu"])
        assert exc.value.code == 2
        assert "positive integer" in capsys.readouterr().err
    assert list_runs(models_root=tmp_path / "models", results_root=tmp_path / "results") == []

    # Off-menu count 37 prints selected total before starting, tracks progress, and saves step 37.
    exit_code = train_main(
        [
            "--preset",
            "micro",
            "--tokenizer",
            "char",
            "--dataset",
            str(dataset_path),
            "--slug",
            "cli-37",
            "--steps",
            "37",
            "--batch-size",
            "2",
            "--seq-len",
            "16",
            "--device",
            "cpu",
        ]
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    lines = stdout.splitlines()
    assert lines[0].startswith("Starting pre-training:")
    assert "steps=37" in lines[0]
    assert any("step    1/37" in line for line in lines)
    assert any("step   37/37" in line for line in lines)
    assert "Completed steps: 37/37" in stdout

    runs = list_runs(models_root=tmp_path / "models", results_root=tmp_path / "results")
    assert len(runs) == 1
    _, _, _, meta = load_checkpoint(runs[0], device="cpu")
    assert meta["step"] == 37
    assert len(load_metrics_jsonl(runs[0].metrics_path)) == 37
