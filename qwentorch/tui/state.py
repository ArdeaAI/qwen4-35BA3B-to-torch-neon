"""Centralized, terminal-independent state machine for the Ratatui TUI."""

import json
import threading
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from qwentorch.config import (
    GenerateConfig,
    ModelPreset,
    PostTrainConfig,
    PostTrainStage,
    PretrainConfig,
    TokenizerKind,
)
from qwentorch.data.pretrain import list_datasets
from qwentorch.runs import (
    DEFAULT_DATASETS_ROOT,
    DEFAULT_MODELS_ROOT,
    DEFAULT_RESULTS_ROOT,
    RunPaths,
    list_runs,
)

PRESET_OPTIONS: tuple[ModelPreset, ...] = ("tiny", "small", "micro")
TOKENIZER_OPTIONS: tuple[TokenizerKind, ...] = ("char", "tiktoken")
DEVICE_OPTIONS: tuple[str, ...] = ("auto", "mps", "cpu")
PRETRAIN_STEPS_OPTIONS: tuple[int, ...] = (50, 100, 200, 500, 1000)
POSTTRAIN_STEPS_OPTIONS: tuple[int, ...] = (25, 50, 100, 200)
BATCH_OPTIONS: tuple[int, ...] = (2, 4, 8, 16)
SEQ_LEN_OPTIONS: tuple[int, ...] = (32, 64, 128, 256)
POSTTRAIN_STAGE_OPTIONS: tuple[PostTrainStage, ...] = ("sft", "dpo")
DPO_BETA_OPTIONS: tuple[float, ...] = (0.05, 0.1, 0.2, 0.5)
TEMPERATURE_OPTIONS: tuple[float, ...] = (0.0, 0.5, 0.8, 1.0, 1.2)
MAX_TOKENS_OPTIONS: tuple[int, ...] = (32, 64, 128, 256)


class Screen(Enum):
    """Top-level navigation tabs in the TUI."""

    HOME = 0
    TRAIN = 1
    POSTTRAIN = 2
    PROMPT = 3
    RUNS = 4


SCREEN_ORDER: tuple[Screen, ...] = (
    Screen.HOME,
    Screen.TRAIN,
    Screen.POSTTRAIN,
    Screen.PROMPT,
    Screen.RUNS,
)

SCREEN_TITLES: dict[Screen, str] = {
    Screen.HOME: "Home",
    Screen.TRAIN: "Pre-Train",
    Screen.POSTTRAIN: "Post-Train",
    Screen.PROMPT: "Prompt",
    Screen.RUNS: "Runs",
}

HOME_MENU_ITEMS: tuple[tuple[str, str, Screen], ...] = (
    ("Pre-Train Base Model", "Train Qwen4-35B-A3B topology from scratch with live loss & MoE telemetry", Screen.TRAIN),
    ("Post-Train (SFT / DPO)", "Fine-tune a saved base snapshot on instructions or preference pairs", Screen.POSTTRAIN),
    ("Prompt Playground", "Run cached autoregressive generation against any saved snapshot", Screen.PROMPT),
    ("Inspect Runs & Plots", "Browse timestamped models/ snapshots and results/ matplotlib artifacts", Screen.RUNS),
)


class TUIAction(Enum):
    """Declarative side-effect actions emitted by `TUIState.handle_key`."""

    QUIT = "quit"
    ABORT_CTRL_C = "abort_ctrl_c"
    START_PRETRAIN = "start_pretrain"
    START_POSTTRAIN = "start_posttrain"
    STOP_JOB = "stop_job"
    RUN_PROMPT = "run_prompt"
    REFRESH = "refresh"


@dataclass
class RunRecord:
    """Discovered run metadata displayed in the Runs, Post-Train, and Prompt views."""

    paths: RunPaths
    stage: str = "unknown"
    final_step: int | None = None
    final_loss: float | None = None
    base_run_id: str | None = None
    plots: tuple[str, ...] = ()


@dataclass
class JobSnapshot:
    """Thread-safe snapshot of active or completed training / prompting jobs."""

    status: str = "idle"
    kind: str = ""
    step: int = 0
    max_steps: int = 0
    latest_loss: float | None = None
    latest_val_loss: float | None = None
    latest_margin: float | None = None
    latest_accuracy: float | None = None
    tokens_per_sec: float | None = None
    loss_history: list[float] = field(default_factory=list)
    expert_utilization: list[float] = field(default_factory=list)
    run_id: str | None = None
    plots: list[str] = field(default_factory=list)
    message: str = "Ready. Use arrows, Space, Enter, Backspace, q, or Ctrl+C."
    prompt_output: str = ""


class TUIState:
    """Centralized UI state managing navigation, options, text input, and workspace discovery."""

    def __init__(
        self,
        *,
        models_root: Path = DEFAULT_MODELS_ROOT,
        results_root: Path = DEFAULT_RESULTS_ROOT,
        datasets_root: Path = DEFAULT_DATASETS_ROOT,
    ) -> None:
        self.models_root = models_root
        self.results_root = results_root
        self.datasets_root = datasets_root

        self.screen: Screen = Screen.HOME
        self.home_index: int = 0

        # Pre-train form state
        self.train_field_index: int = 0
        self.train_preset_idx: int = 0
        self.train_tokenizer_idx: int = 0
        self.train_dataset_idx: int = 0  # 0 = built-in starter dataset
        self.train_steps_idx: int = 2
        self.train_batch_idx: int = 2
        self.train_seq_idx: int = 2
        self.train_device_idx: int = 0

        # Post-train form state
        self.post_field_index: int = 0
        self.post_stage_idx: int = 0
        self.post_run_idx: int = 0
        self.post_steps_idx: int = 2
        self.post_beta_idx: int = 1
        self.post_device_idx: int = 0

        # Prompt playground state
        self.prompt_field_index: int = 0
        self.prompt_run_idx: int = 0
        self.prompt_temp_idx: int = 2
        self.prompt_max_tokens_idx: int = 1
        self.prompt_text: str = "First Citizen:"
        self.prompt_editing: bool = False

        # Runs browser state
        self.runs_index: int = 0

        # Workspace snapshots & live worker telemetry
        self.datasets: list[Path] = []
        self.runs: list[RunRecord] = []
        self._job_lock = threading.Lock()
        self._job = JobSnapshot()

        self.refresh_workspace()

    def refresh_workspace(self) -> None:
        """Reload discovered datasets and timestamped model runs from disk."""
        self.datasets = list_datasets(self.datasets_root)
        discovered = list_runs(models_root=self.models_root, results_root=self.results_root)
        records: list[RunRecord] = []
        for paths in discovered:
            records.append(self._load_run_record(paths))
        self.runs = records

        if self.train_dataset_idx > len(self.datasets):
            self.train_dataset_idx = 0
        if self.runs:
            self.post_run_idx = min(self.post_run_idx, len(self.runs) - 1)
            self.prompt_run_idx = min(self.prompt_run_idx, len(self.runs) - 1)
            self.runs_index = min(self.runs_index, len(self.runs) - 1)
        else:
            self.post_run_idx = 0
            self.prompt_run_idx = 0
            self.runs_index = 0

    def _load_run_record(self, paths: RunPaths) -> RunRecord:
        plots = tuple(sorted(path.name for path in paths.results_dir.glob("*.png"))) if paths.results_dir.exists() else ()
        if not paths.summary_path.exists():
            return RunRecord(paths=paths, plots=plots)
        try:
            payload: dict[str, Any] = json.loads(paths.summary_path.read_text(encoding="utf-8"))
        except OSError, json.JSONDecodeError:
            return RunRecord(paths=paths, plots=plots)

        raw_loss = payload.get("final_ce_loss", payload.get("final_primary_loss", payload.get("final_train_loss")))
        return RunRecord(
            paths=paths,
            stage=str(payload.get("stage", "pretrain")),
            final_step=int(payload["final_step"]) if payload.get("final_step") is not None else None,
            final_loss=float(raw_loss) if raw_loss is not None else None,
            base_run_id=str(payload["base_run_id"]) if payload.get("base_run_id") else None,
            plots=plots,
        )

    def snapshot_job(self) -> JobSnapshot:
        """Return a thread-safe copy of the current background job telemetry."""
        with self._job_lock:
            return JobSnapshot(
                status=self._job.status,
                kind=self._job.kind,
                step=self._job.step,
                max_steps=self._job.max_steps,
                latest_loss=self._job.latest_loss,
                latest_val_loss=self._job.latest_val_loss,
                latest_margin=self._job.latest_margin,
                latest_accuracy=self._job.latest_accuracy,
                tokens_per_sec=self._job.tokens_per_sec,
                loss_history=list(self._job.loss_history),
                expert_utilization=list(self._job.expert_utilization),
                run_id=self._job.run_id,
                plots=list(self._job.plots),
                message=self._job.message,
                prompt_output=self._job.prompt_output,
            )

    def update_job(self, **kwargs: Any) -> None:
        with self._job_lock:
            for key, value in kwargs.items():
                setattr(self._job, key, value)

    def append_loss_point(self, loss: float) -> None:
        with self._job_lock:
            self._job.loss_history.append(loss)
            if len(self._job.loss_history) > 120:
                self._job.loss_history = self._job.loss_history[-120:]

    def append_prompt_chunk(self, chunk: str) -> None:
        with self._job_lock:
            self._job.prompt_output += chunk

    def is_job_running(self) -> bool:
        with self._job_lock:
            return self._job.status == "running"

    def selected_dataset_label(self) -> str:
        if self.train_dataset_idx == 0:
            return "starter (tinyshakespeare.txt)"
        return self.datasets[self.train_dataset_idx - 1].name

    def selected_dataset_path(self) -> Path | None:
        if self.train_dataset_idx == 0:
            return None
        return self.datasets[self.train_dataset_idx - 1]

    def selected_post_run_id(self) -> str | None:
        if not self.runs:
            return None
        return self.runs[self.post_run_idx].paths.run_id

    def selected_prompt_run_id(self) -> str | None:
        if not self.runs:
            return None
        return self.runs[self.prompt_run_idx].paths.run_id

    def build_pretrain_config(self) -> PretrainConfig:
        preset = PRESET_OPTIONS[self.train_preset_idx]
        steps = PRETRAIN_STEPS_OPTIONS[self.train_steps_idx]
        return PretrainConfig(
            preset=preset,
            tokenizer=TOKENIZER_OPTIONS[self.train_tokenizer_idx],
            dataset_path=self.selected_dataset_path(),
            slug=f"tui-{preset}",
            max_steps=steps,
            batch_size=BATCH_OPTIONS[self.train_batch_idx],
            sequence_length=SEQ_LEN_OPTIONS[self.train_seq_idx],
            eval_interval=max(5, steps // 5),
            save_interval=max(10, steps // 2),
            device=DEVICE_OPTIONS[self.train_device_idx],
        )

    def build_posttrain_config(self) -> PostTrainConfig:
        stage = POSTTRAIN_STAGE_OPTIONS[self.post_stage_idx]
        steps = POSTTRAIN_STEPS_OPTIONS[self.post_steps_idx]
        return PostTrainConfig(
            stage=stage,
            base_run_id=self.selected_post_run_id(),
            slug=f"tui-{stage}",
            max_steps=steps,
            dpo_beta=DPO_BETA_OPTIONS[self.post_beta_idx],
            eval_interval=max(5, steps // 5),
            save_interval=max(10, steps // 2),
            device=DEVICE_OPTIONS[self.post_device_idx],
        )

    def build_generate_config(self) -> GenerateConfig:
        return GenerateConfig(
            max_new_tokens=MAX_TOKENS_OPTIONS[self.prompt_max_tokens_idx],
            temperature=TEMPERATURE_OPTIONS[self.prompt_temp_idx],
            device=DEVICE_OPTIONS[self.train_device_idx],
        )

    def train_fields(self) -> list[tuple[str, str]]:
        action_label = "Stop Running Job" if self.is_job_running() else "Start Pre-Training"
        return [
            ("Preset", PRESET_OPTIONS[self.train_preset_idx]),
            ("Tokenizer", TOKENIZER_OPTIONS[self.train_tokenizer_idx]),
            ("Dataset", self.selected_dataset_label()),
            ("Steps", str(PRETRAIN_STEPS_OPTIONS[self.train_steps_idx])),
            ("Batch Size", str(BATCH_OPTIONS[self.train_batch_idx])),
            ("Seq Length", str(SEQ_LEN_OPTIONS[self.train_seq_idx])),
            ("Device", DEVICE_OPTIONS[self.train_device_idx]),
            ("Action", action_label),
        ]

    def posttrain_fields(self) -> list[tuple[str, str]]:
        action_label = "Stop Running Job" if self.is_job_running() else "Start Post-Training"
        base_label = self.selected_post_run_id() or "(no saved runs yet)"
        return [
            ("Stage", POSTTRAIN_STAGE_OPTIONS[self.post_stage_idx].upper()),
            ("Base Run", base_label),
            ("Steps", str(POSTTRAIN_STEPS_OPTIONS[self.post_steps_idx])),
            ("DPO Beta", f"{DPO_BETA_OPTIONS[self.post_beta_idx]:.2f}"),
            ("Device", DEVICE_OPTIONS[self.post_device_idx]),
            ("Action", action_label),
        ]

    def prompt_fields(self) -> list[tuple[str, str]]:
        run_label = self.selected_prompt_run_id() or "(no saved runs yet)"
        edit_marker = " [EDITING]" if self.prompt_editing else ""
        return [
            ("Snapshot", run_label),
            ("Temperature", f"{TEMPERATURE_OPTIONS[self.prompt_temp_idx]:.1f}"),
            ("Max Tokens", str(MAX_TOKENS_OPTIONS[self.prompt_max_tokens_idx])),
            (f"Prompt{edit_marker}", self.prompt_text or "(empty)"),
            ("Action", "Generate Completion"),
        ]

    def _cycle_screen(self, delta: int) -> None:
        next_idx = (self.screen.value + delta) % len(SCREEN_ORDER)
        self.screen = SCREEN_ORDER[next_idx]
        self.prompt_editing = False

    def _adjust_train_field(self, delta: int) -> None:
        idx = self.train_field_index
        if idx == 0:
            self.train_preset_idx = (self.train_preset_idx + delta) % len(PRESET_OPTIONS)
        elif idx == 1:
            self.train_tokenizer_idx = (self.train_tokenizer_idx + delta) % len(TOKENIZER_OPTIONS)
        elif idx == 2:
            total = len(self.datasets) + 1
            self.train_dataset_idx = (self.train_dataset_idx + delta) % total
        elif idx == 3:
            self.train_steps_idx = (self.train_steps_idx + delta) % len(PRETRAIN_STEPS_OPTIONS)
        elif idx == 4:
            self.train_batch_idx = (self.train_batch_idx + delta) % len(BATCH_OPTIONS)
        elif idx == 5:
            self.train_seq_idx = (self.train_seq_idx + delta) % len(SEQ_LEN_OPTIONS)
        elif idx == 6:
            self.train_device_idx = (self.train_device_idx + delta) % len(DEVICE_OPTIONS)

    def _adjust_posttrain_field(self, delta: int) -> None:
        idx = self.post_field_index
        if idx == 0:
            self.post_stage_idx = (self.post_stage_idx + delta) % len(POSTTRAIN_STAGE_OPTIONS)
        elif idx == 1 and self.runs:
            self.post_run_idx = (self.post_run_idx + delta) % len(self.runs)
        elif idx == 2:
            self.post_steps_idx = (self.post_steps_idx + delta) % len(POSTTRAIN_STEPS_OPTIONS)
        elif idx == 3:
            self.post_beta_idx = (self.post_beta_idx + delta) % len(DPO_BETA_OPTIONS)
        elif idx == 4:
            self.post_device_idx = (self.post_device_idx + delta) % len(DEVICE_OPTIONS)

    def _adjust_prompt_field(self, delta: int) -> None:
        idx = self.prompt_field_index
        if idx == 0 and self.runs:
            self.prompt_run_idx = (self.prompt_run_idx + delta) % len(self.runs)
        elif idx == 1:
            self.prompt_temp_idx = (self.prompt_temp_idx + delta) % len(TEMPERATURE_OPTIONS)
        elif idx == 2:
            self.prompt_max_tokens_idx = (self.prompt_max_tokens_idx + delta) % len(MAX_TOKENS_OPTIONS)

    def _handle_prompt_editing_key(self, code: str) -> TUIAction | None:
        if code == "Enter":
            self.prompt_editing = False
            return TUIAction.RUN_PROMPT
        if code == "Esc":
            self.prompt_editing = False
            return None
        if code == "Backspace":
            self.prompt_text = self.prompt_text[:-1]
            return None
        if len(code) == 1 and code.isprintable():
            self.prompt_text += code
        return None

    def handle_key(self, code: str, *, ctrl: bool = False) -> TUIAction | None:
        """Process one key event and return an optional action for the controller."""
        # Never override native Ctrl-C: always abort immediately, even inside text editing.
        if ctrl and code.lower() == "c":
            return TUIAction.ABORT_CTRL_C

        if self.screen == Screen.PROMPT and self.prompt_editing:
            return self._handle_prompt_editing_key(code)

        if code == "q":
            return TUIAction.QUIT

        if code == "Backspace":
            if self.screen != Screen.HOME:
                self.screen = Screen.HOME
            return None

        if self.screen == Screen.HOME:
            return self._handle_home_key(code)
        if self.screen == Screen.TRAIN:
            return self._handle_train_key(code)
        if self.screen == Screen.POSTTRAIN:
            return self._handle_posttrain_key(code)
        if self.screen == Screen.PROMPT:
            return self._handle_prompt_key(code)
        if self.screen == Screen.RUNS:
            return self._handle_runs_key(code)
        return None

    def _handle_home_key(self, code: str) -> TUIAction | None:
        if code == "Up":
            self.home_index = (self.home_index - 1) % len(HOME_MENU_ITEMS)
        elif code == "Down":
            self.home_index = (self.home_index + 1) % len(HOME_MENU_ITEMS)
        elif code == "Left":
            self._cycle_screen(-1)
        elif code == "Right":
            self._cycle_screen(1)
        elif code in ("Enter", " "):
            self.screen = HOME_MENU_ITEMS[self.home_index][2]
            return TUIAction.REFRESH
        return None

    def _handle_train_key(self, code: str) -> TUIAction | None:
        num_fields = len(self.train_fields())
        action_row = num_fields - 1
        if code == "Up":
            self.train_field_index = (self.train_field_index - 1) % num_fields
        elif code == "Down":
            self.train_field_index = (self.train_field_index + 1) % num_fields
        elif code == "Left":
            if self.train_field_index == action_row:
                self._cycle_screen(-1)
            else:
                self._adjust_train_field(-1)
        elif code == "Right":
            if self.train_field_index == action_row:
                self._cycle_screen(1)
            else:
                self._adjust_train_field(1)
        elif code == " ":
            if self.train_field_index == action_row:
                return TUIAction.STOP_JOB if self.is_job_running() else TUIAction.START_PRETRAIN
            self._adjust_train_field(1)
        elif code == "Enter":
            if self.train_field_index == action_row:
                return TUIAction.STOP_JOB if self.is_job_running() else TUIAction.START_PRETRAIN
            self._adjust_train_field(1)
        return None

    def _handle_posttrain_key(self, code: str) -> TUIAction | None:
        num_fields = len(self.posttrain_fields())
        action_row = num_fields - 1
        if code == "Up":
            self.post_field_index = (self.post_field_index - 1) % num_fields
        elif code == "Down":
            self.post_field_index = (self.post_field_index + 1) % num_fields
        elif code == "Left":
            if self.post_field_index == action_row:
                self._cycle_screen(-1)
            else:
                self._adjust_posttrain_field(-1)
        elif code == "Right":
            if self.post_field_index == action_row:
                self._cycle_screen(1)
            else:
                self._adjust_posttrain_field(1)
        elif code in (" ", "Enter"):
            if self.post_field_index == action_row:
                return TUIAction.STOP_JOB if self.is_job_running() else TUIAction.START_POSTTRAIN
            self._adjust_posttrain_field(1)
        return None

    def _handle_prompt_key(self, code: str) -> TUIAction | None:
        num_fields = len(self.prompt_fields())
        prompt_row = 3
        action_row = 4
        if code == "Up":
            self.prompt_field_index = (self.prompt_field_index - 1) % num_fields
        elif code == "Down":
            self.prompt_field_index = (self.prompt_field_index + 1) % num_fields
        elif code == "Left":
            if self.prompt_field_index in (prompt_row, action_row):
                self._cycle_screen(-1)
            else:
                self._adjust_prompt_field(-1)
        elif code == "Right":
            if self.prompt_field_index in (prompt_row, action_row):
                self._cycle_screen(1)
            else:
                self._adjust_prompt_field(1)
        elif code in (" ", "Enter"):
            if self.prompt_field_index == prompt_row:
                self.prompt_editing = True
            elif self.prompt_field_index == action_row:
                return TUIAction.RUN_PROMPT
            else:
                self._adjust_prompt_field(1)
        return None

    def _handle_runs_key(self, code: str) -> TUIAction | None:
        if code == "Up" and self.runs:
            self.runs_index = (self.runs_index - 1) % len(self.runs)
        elif code == "Down" and self.runs:
            self.runs_index = (self.runs_index + 1) % len(self.runs)
        elif code == "Left":
            self._cycle_screen(-1)
        elif code == "Right":
            self._cycle_screen(1)
        elif code == " ":
            return TUIAction.REFRESH
        elif code == "Enter" and self.runs:
            # Pressing Enter on a saved run jumps straight to the Prompt Playground with that run selected.
            self.prompt_run_idx = self.runs_index
            self.screen = Screen.PROMPT
        return None
