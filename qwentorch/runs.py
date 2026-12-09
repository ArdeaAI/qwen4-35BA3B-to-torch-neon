"""Run ID generation, artifact path resolution, and run discovery."""

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

DEFAULT_MODELS_ROOT = Path("models")
DEFAULT_RESULTS_ROOT = Path("results")
DEFAULT_DATASETS_ROOT = Path("datasets")

RUN_ID_PATTERN = re.compile(r"^\d{8}_\d{6}-[a-z0-9][a-z0-9-]*$")
_SLUG_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9]+")


def sanitize_slug(slug: str) -> str:
    """Normalize a run slug into lowercase hyphen-separated ASCII tokens."""
    cleaned = _SLUG_NON_ALNUM_PATTERN.sub("-", slug.strip().lower()).strip("-")
    if not cleaned:
        raise ValueError(f"Run slug must contain at least one ASCII alphanumeric character, got {slug!r}.")
    return cleaned


def make_run_id(slug: str, timestamp: datetime | None = None) -> str:
    """Create a sortable run identifier in `YYYYMMDD_HHMMSS-<slug>` format."""
    moment = timestamp if timestamp is not None else datetime.now()
    return f"{moment.strftime('%Y%m%d_%H%M%S')}-{sanitize_slug(slug)}"


def validate_run_id(run_id: str) -> str:
    """Verify that a run identifier matches `YYYYMMDD_HHMMSS-<slug>` with no path traversal."""
    if not RUN_ID_PATTERN.match(run_id):
        raise ValueError(f"Invalid run_id {run_id!r}; expected format YYYYMMDD_HHMMSS-<slug>.")
    return run_id


@dataclass(frozen=True)
class RunPaths:
    """Paired model snapshot and results artifact directories for a single run."""

    run_id: str
    model_dir: Path
    results_dir: Path

    def __post_init__(self) -> None:
        validate_run_id(self.run_id)

    @property
    def config_path(self) -> Path:
        return self.model_dir / "config.json"

    @property
    def checkpoint_path(self) -> Path:
        return self.model_dir / "checkpoint.pt"

    @property
    def tokenizer_path(self) -> Path:
        return self.model_dir / "tokenizer.json"

    @property
    def metrics_path(self) -> Path:
        return self.results_dir / "metrics.jsonl"

    @property
    def summary_path(self) -> Path:
        return self.results_dir / "summary.json"

    def ensure_dirs(self) -> None:
        """Create both snapshot and results directories."""
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)


def resolve_run_paths(
    run_id: str,
    *,
    models_root: Path = DEFAULT_MODELS_ROOT,
    results_root: Path = DEFAULT_RESULTS_ROOT,
) -> RunPaths:
    """Resolve `RunPaths` for an existing or explicit run identifier."""
    validated_id = validate_run_id(run_id)
    return RunPaths(
        run_id=validated_id,
        model_dir=models_root / validated_id,
        results_dir=results_root / validated_id,
    )


def create_run_paths(
    slug: str,
    *,
    models_root: Path = DEFAULT_MODELS_ROOT,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    timestamp: datetime | None = None,
    exist_ok: bool = False,
) -> RunPaths:
    """Allocate a new timestamped run and create its paired output directories."""
    run_paths = resolve_run_paths(
        make_run_id(slug, timestamp=timestamp),
        models_root=models_root,
        results_root=results_root,
    )
    if not exist_ok and (run_paths.model_dir.exists() or run_paths.results_dir.exists()):
        raise FileExistsError(f"Run directories already exist for {run_paths.run_id}.")
    run_paths.ensure_dirs()
    return run_paths


def list_runs(
    *,
    models_root: Path = DEFAULT_MODELS_ROOT,
    results_root: Path = DEFAULT_RESULTS_ROOT,
) -> list[RunPaths]:
    """Return discovered runs under `models_root`, ordered newest first."""
    if not models_root.exists():
        return []
    discovered = [
        resolve_run_paths(entry.name, models_root=models_root, results_root=results_root) for entry in models_root.iterdir() if entry.is_dir() and RUN_ID_PATTERN.match(entry.name)
    ]
    return sorted(discovered, key=lambda item: item.run_id, reverse=True)


def latest_run(
    *,
    models_root: Path = DEFAULT_MODELS_ROOT,
    results_root: Path = DEFAULT_RESULTS_ROOT,
) -> RunPaths | None:
    """Return the most recent run under `models_root`, or `None` if none exist."""
    runs = list_runs(models_root=models_root, results_root=results_root)
    return runs[0] if runs else None
