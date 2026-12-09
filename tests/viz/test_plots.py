"""Unit tests for headless matplotlib diagnostic plot generation."""

import json
from pathlib import Path

import pytest

from qwentorch.viz.plots import load_metrics_jsonl, render_pretrain_plots

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_render_pretrain_plots_creates_valid_png_files(tmp_path: Path) -> None:
    metrics_file = tmp_path / "metrics.jsonl"
    rows = [
        {
            "step": step,
            "total_loss": 3.0 - 0.2 * step,
            "ce_loss": 2.9 - 0.2 * step,
            "aux_loss": 2.0 + 0.01 * step,
            "val_ce_loss": (2.95 - 0.18 * step) if step in (1, 5) else None,
            "perplexity": 18.0 - 1.5 * step,
            "learning_rate": 1e-3 * (step / 5),
            "grad_norm": 1.2 / step,
            "expert_utilization": [0.24, 0.26, 0.25, 0.25],
        }
        for step in range(1, 6)
    ]
    metrics_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    loaded = load_metrics_jsonl(metrics_file)
    assert len(loaded) == 5

    out_dir = tmp_path / "plots"
    plot_paths = render_pretrain_plots(loaded, out_dir, run_id="20261209_120000-test")
    names = [path.name for path in plot_paths]
    assert names == [
        "loss_and_perplexity.png",
        "optimization_dynamics.png",
        "moe_expert_utilization.png",
    ]
    for path in plot_paths:
        assert path.exists()
        raw = path.read_bytes()
        assert raw.startswith(PNG_MAGIC)
        assert len(raw) > 1000


def test_render_pretrain_plots_rejects_empty_records(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        render_pretrain_plots([], tmp_path)
