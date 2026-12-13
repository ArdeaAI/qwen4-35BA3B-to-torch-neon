"""Unit, controller, and real PTY integration tests for the Ratatui TUI."""

import fcntl
import json
import os
import pty
import re
import select
import string
import struct
import subprocess
import sys
import termios
import time
from pathlib import Path

import pytest

from qwentorch.config import PretrainConfig
from qwentorch.engine.pretrain import load_checkpoint
from qwentorch.main import main as app_main
from qwentorch.tui.app import TUIController, run_tui
from qwentorch.tui.state import Screen, TUIAction, TUIState
from qwentorch.viz.plots import load_metrics_jsonl

_MOUSE_CAPTURE_SEQUENCES = (b"?1000h", b"?1002h", b"?1003h", b"?1006h")


def test_tui_state_keyboard_navigation_selection_and_ctrl_c(tmp_path: Path) -> None:
    state = TUIState(
        models_root=tmp_path / "models",
        results_root=tmp_path / "results",
        datasets_root=tmp_path / "datasets",
    )
    assert state.screen == Screen.HOME
    assert state.home_index == 0

    # Arrow navigation on Home menu and Enter opens selected view.
    assert state.handle_key("Down") is None
    assert state.home_index == 1
    assert state.handle_key("Enter") == TUIAction.REFRESH
    assert state.screen == Screen.POSTTRAIN

    # Backspace returns cleanly to Home.
    assert state.handle_key("Backspace") is None
    assert state.screen == Screen.HOME

    # Space on first Home menu item opens Pre-Train; arrows + Space toggle options.
    assert state.handle_key("Up") is None
    assert state.handle_key(" ") == TUIAction.REFRESH
    assert state.screen == Screen.TRAIN

    initial_preset = state.train_preset_idx
    assert state.handle_key(" ") is None
    assert state.train_preset_idx != initial_preset
    assert state.handle_key("Left") is None
    assert state.train_preset_idx == initial_preset

    # Navigate to Action row and trigger START_PRETRAIN with Enter.
    for _ in range(len(state.train_fields()) - 1):
        state.handle_key("Down")
    assert state.handle_key("Enter") == TUIAction.START_PRETRAIN

    # Right arrow on action row cycles top-level tabs.
    assert state.handle_key("Right") is None
    assert state.screen == Screen.POSTTRAIN

    # Prompt screen text editing: 'q' inserts literal 'q', Backspace deletes, Enter submits, Ctrl-C still aborts!
    state.screen = Screen.PROMPT
    state.prompt_field_index = 3
    state.prompt_text = "Hi"
    assert state.handle_key("Enter") is None
    assert state.prompt_editing is True
    assert state.handle_key(" ") is None
    assert state.handle_key("q") is None
    assert state.prompt_text == "Hi q"
    assert state.handle_key("Backspace") is None
    assert state.prompt_text == "Hi "
    # Even inside text editing, Ctrl+C must never be overridden.
    assert state.handle_key("c", ctrl=True) == TUIAction.ABORT_CTRL_C
    assert state.handle_key("Enter") == TUIAction.RUN_PROMPT
    assert state.prompt_editing is False

    # Outside editing, 'q' quits cleanly.
    assert state.handle_key("q") == TUIAction.QUIT


def test_tui_controller_runs_pretrain_and_prompt_jobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets_root = tmp_path / "datasets"
    models_root = tmp_path / "models"
    results_root = tmp_path / "results"
    datasets_root.mkdir(parents=True, exist_ok=True)

    corpus = datasets_root / "tiny.txt"
    corpus.write_text("alpha beta gamma delta epsilon!\n" * 40, encoding="utf-8")

    state = TUIState(models_root=models_root, results_root=results_root, datasets_root=datasets_root)
    assert len(state.datasets) == 1
    controller = TUIController(state)

    # Override build_pretrain_config to run a fast 3-step micro CPU job in the controller worker thread.
    monkeypatch.setattr(
        state,
        "build_pretrain_config",
        lambda: PretrainConfig(
            preset="micro",
            tokenizer="char",
            dataset_path=corpus,
            slug="tui-worker-smoke",
            max_steps=3,
            batch_size=2,
            sequence_length=16,
            eval_interval=3,
            save_interval=3,
            device="cpu",
        ),
    )

    assert controller.dispatch(TUIAction.START_PRETRAIN) is False
    controller.wait_for_worker(timeout=30.0)

    job = state.snapshot_job()
    assert job.status == "done"
    assert job.step == 3
    assert len(job.loss_history) == 3
    assert len(job.expert_utilization) == 4
    assert job.run_id is not None
    assert len(job.plots) == 3
    assert len(state.runs) == 1

    # Now trigger prompt generation from the newly discovered snapshot.
    state.prompt_text = "alpha "
    state.train_device_idx = 2  # cpu
    state.prompt_max_tokens_idx = 0
    assert controller.dispatch(TUIAction.RUN_PROMPT) is False
    controller.wait_for_worker(timeout=20.0)

    prompt_job = state.snapshot_job()
    assert prompt_job.status == "done"
    assert prompt_job.prompt_output.startswith("alpha ")


def test_run_tui_rejects_non_tty_cleanly(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert run_tui() == 1
    assert "interactive terminal" in capsys.readouterr().err
    assert app_main([]) == 1


def _run_app_in_pty(key_sequences: tuple[bytes, ...], *, cwd: Path) -> tuple[int, bytes]:
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
    proc = subprocess.Popen(
        [sys.executable, "-m", "qwentorch.main"],
        cwd=str(cwd),
        stdin=slave,
        stdout=slave,
        stderr=slave,
        close_fds=True,
    )
    os.close(slave)

    chunks: list[bytes] = []
    keys_sent = False
    deadline = time.time() + 8.0
    try:
        while time.time() < deadline:
            ready, _, _ = select.select([master], [], [], 0.1)
            if ready:
                try:
                    data = os.read(master, 8192)
                    if not data:
                        break
                    chunks.append(data)
                except OSError:
                    break

            combined = b"".join(chunks)
            if not keys_sent and b"Qwen4-35B-A3B" in combined:
                for seq in key_sequences:
                    os.write(master, seq)
                    time.sleep(0.06)
                keys_sent = True

            if proc.poll() is not None:
                # Drain any final restore escape codes written on exit.
                while select.select([master], [], [], 0.05)[0]:
                    try:
                        tail = os.read(master, 8192)
                        if not tail:
                            break
                        chunks.append(tail)
                    except OSError:
                        break
                break

        return_code = proc.wait(timeout=3.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)
        os.close(master)
    return return_code, b"".join(chunks)


def test_ratatui_pty_navigation_no_mouse_capture_and_native_ctrl_c(tmp_path: Path) -> None:
    # 1. Navigate with arrows, Enter, Backspace, and quit with 'q'.
    code_q, output_q = _run_app_in_pty((b"\x1b[B", b"\r", b"\x1b[C", b"\x7f", b"q"), cwd=tmp_path)
    assert code_q == 0
    assert b"Qwen4-35B-A3B" in output_q
    # Alternate screen must be exited cleanly on shutdown.
    assert b"\x1b[?1049l" in output_q
    # Must never hijack terminal mouse control/scrolling.
    for seq in _MOUSE_CAPTURE_SEQUENCES:
        assert seq not in output_q

    # 2. Ctrl+C must exit immediately with standard SIGINT status 130 and restore terminal.
    code_ctrl_c, output_ctrl_c = _run_app_in_pty((b"\x03",), cwd=tmp_path)
    assert code_ctrl_c == 130
    assert b"\x1b[?1049l" in output_ctrl_c
    for seq in _MOUSE_CAPTURE_SEQUENCES:
        assert seq not in output_ctrl_c


def test_tui_custom_steps_defaults_presets_validation_and_ctrl_c(tmp_path: Path) -> None:
    state = TUIState(
        models_root=tmp_path / "models",
        results_root=tmp_path / "results",
        datasets_root=tmp_path / "datasets",
    )

    # Defaults preserved and displayed before starting for Pre-Train, SFT, and DPO.
    assert state.train_steps == 200
    assert state.build_pretrain_config().max_steps == 200
    assert dict(state.train_fields())["Steps"] == "200"
    assert dict(state.train_fields())["Action"] == "Start (200 steps)"

    assert state.post_steps == 100
    assert state.build_posttrain_config().stage == "sft"
    assert state.build_posttrain_config().max_steps == 100
    assert dict(state.posttrain_fields())["Steps"] == "100"
    assert dict(state.posttrain_fields())["Action"] == "Start SFT (100)"

    # Switch Post-Train stage to DPO and confirm default 100 is shown before starting.
    state.screen = Screen.POSTTRAIN
    state.post_field_index = 0
    assert state.handle_key("Right") is None
    assert state.build_posttrain_config().stage == "dpo"
    assert state.build_posttrain_config().max_steps == 100
    assert dict(state.posttrain_fields())["Action"] == "Start DPO (100)"

    # Pre-Train: preset stepping with Left/Right/Space, Enter edit, invalid rejection, Esc cancel, and custom 37.
    state.screen = Screen.TRAIN
    state.train_field_index = 3  # Steps row
    assert state.handle_key("Right") is None
    assert state.train_steps == 500
    assert state.handle_key("Left") is None
    assert state.train_steps == 200
    assert state.handle_key(" ") is None
    assert state.train_steps == 500

    # Enter edit mode, clear digits, submit invalid values (empty, 0, -5, abc, 3.5).
    assert state.handle_key("Enter") is None
    assert state.train_steps_editing is True
    for _ in range(3):
        state.handle_key("Backspace")
    for bad in ("", "0", "-5", "abc", "3.5"):
        for ch in bad:
            assert state.handle_key(ch) is None
        assert state.handle_key("Enter") is None
        assert state.train_steps_editing is True
        assert state.train_steps_error is not None
        assert "positive integer" in state.train_steps_error
        assert state.train_steps == 500  # Previous committed count unchanged.
        for _ in range(len(bad)):
            state.handle_key("Backspace")

    # Ctrl+C during step editing still aborts immediately; 'q' appends to buffer instead of quitting.
    assert state.handle_key("q") is None
    assert state.train_steps_input == "q"
    assert state.handle_key("c", ctrl=True) == TUIAction.ABORT_CTRL_C

    # Esc cancels editing and restores committed value.
    assert state.handle_key("Esc") is None
    assert state.train_steps_editing is False
    assert state.train_steps_input == "500"
    assert state.train_steps_error is None

    # Direct digit entry sets off-menu count 37 cleanly.
    assert state.handle_key("3") is None
    assert state.train_steps_editing is True
    assert state.handle_key("7") is None
    assert state.handle_key("Enter") is None
    assert state.train_steps_editing is False
    assert state.train_steps == 37
    assert state.build_pretrain_config().max_steps == 37
    assert dict(state.train_fields())["Steps"] == "37"
    assert dict(state.train_fields())["Action"] == "Start (37 steps)"

    # Post-Train (SFT and DPO): invalid input rejected and off-menu count 37 accepted via Enter edit flow.
    state.screen = Screen.POSTTRAIN
    state.post_stage_idx = 0  # SFT
    state.post_field_index = 2  # Steps row
    assert state.handle_key("Enter") is None
    assert state.post_steps_editing is True
    for _ in range(3):
        state.handle_key("Backspace")
    assert state.handle_key("0") is None
    assert state.handle_key("Enter") is None
    assert state.post_steps_editing is True
    assert state.post_steps_error is not None
    assert state.post_steps == 100

    # Replace '0' with '37' and confirm.
    assert state.handle_key("Backspace") is None
    assert state.handle_key("3") is None
    assert state.handle_key("7") is None
    assert state.handle_key("Enter") is None
    assert state.post_steps_editing is False
    assert state.post_steps == 37
    assert state.build_posttrain_config().stage == "sft"
    assert state.build_posttrain_config().max_steps == 37
    assert dict(state.posttrain_fields())["Action"] == "Start SFT (37)"

    # Switching stage to DPO keeps custom count 37 visible before starting.
    state.post_field_index = 0
    assert state.handle_key("Right") is None
    assert state.build_posttrain_config().stage == "dpo"
    assert state.build_posttrain_config().max_steps == 37
    assert dict(state.posttrain_fields())["Action"] == "Start DPO (37)"


def test_tui_controller_blocks_invalid_steps_and_runs_37_steps_across_all_stages(tmp_path: Path) -> None:
    datasets_root = tmp_path / "datasets"
    models_root = tmp_path / "models"
    results_root = tmp_path / "results"
    datasets_root.mkdir(parents=True, exist_ok=True)

    corpus = datasets_root / "ascii.txt"
    corpus.write_text((string.ascii_letters + string.digits + " .,!?:-'\n") * 25, encoding="utf-8")

    state = TUIState(models_root=models_root, results_root=results_root, datasets_root=datasets_root)
    controller = TUIController(state)

    # Guard against invalid step values reaching controller launch.
    state.train_steps_input = "0"
    assert controller.dispatch(TUIAction.START_PRETRAIN) is False
    assert state.snapshot_job().status == "error"
    assert "positive integer" in state.snapshot_job().message
    assert state.runs == []

    state.post_steps_input = "-5"
    assert controller.dispatch(TUIAction.START_POSTTRAIN) is False
    assert state.snapshot_job().status == "error"
    assert "positive integer" in state.snapshot_job().message

    # 1. Pre-Train via TUI keyboard sequence: preset=micro, dataset=ascii.txt, steps=37, batch=2, seq=32, device=cpu.
    state.screen = Screen.TRAIN
    state.train_steps_input = "200"
    state.train_steps = 200
    state.train_steps_error = None
    state.train_preset_idx = 2  # micro
    state.train_dataset_idx = 1  # ascii.txt
    state.train_batch_idx = 0  # 2
    state.train_seq_idx = 0  # 32
    state.train_device_idx = 2  # cpu
    state.train_field_index = 3  # Steps
    for key in ("3", "7", "Enter"):
        assert state.handle_key(key) is None
    assert state.build_pretrain_config().max_steps == 37

    state.train_field_index = len(state.train_fields()) - 1
    assert state.handle_key("Enter") == TUIAction.START_PRETRAIN
    assert controller.dispatch(TUIAction.START_PRETRAIN) is False
    controller.wait_for_worker(timeout=60.0)

    pre_job = state.snapshot_job()
    assert pre_job.status == "done"
    assert pre_job.step == 37
    assert pre_job.max_steps == 37
    assert "(37/37 steps" in pre_job.message
    assert pre_job.run_id is not None
    pre_run = next(rec for rec in state.runs if rec.paths.run_id == pre_job.run_id)
    assert pre_run.final_step == 37
    _, _, _, pre_meta = load_checkpoint(pre_run.paths, device="cpu")
    assert pre_meta["step"] == 37
    assert len(load_metrics_jsonl(pre_run.paths.metrics_path)) == 37

    # 2. Post-Train SFT for 37 steps via TUI state + controller.
    state.screen = Screen.POSTTRAIN
    state.post_stage_idx = 0  # sft
    state.post_run_idx = 0
    state.post_device_idx = 2  # cpu
    state.post_steps_input = "100"
    state.post_steps = 100
    state.post_steps_error = None
    state.post_field_index = 2  # Steps
    for key in ("3", "7", "Enter"):
        assert state.handle_key(key) is None
    assert state.build_posttrain_config().stage == "sft"
    assert state.build_posttrain_config().max_steps == 37

    state.post_field_index = len(state.posttrain_fields()) - 1
    assert state.handle_key("Enter") == TUIAction.START_POSTTRAIN
    assert controller.dispatch(TUIAction.START_POSTTRAIN) is False
    controller.wait_for_worker(timeout=60.0)

    sft_job = state.snapshot_job()
    assert sft_job.status == "done"
    assert sft_job.kind == "sft"
    assert sft_job.step == 37
    assert sft_job.max_steps == 37
    assert "(37/37 steps)" in sft_job.message
    assert sft_job.run_id is not None
    sft_run = next(rec for rec in state.runs if rec.paths.run_id == sft_job.run_id)
    assert sft_run.final_step == 37
    _, _, _, sft_meta = load_checkpoint(sft_run.paths, device="cpu")
    assert sft_meta["step"] == 37
    assert sft_meta["stage"] == "sft"
    assert len(load_metrics_jsonl(sft_run.paths.metrics_path)) == 37
    assert json.loads(sft_run.paths.summary_path.read_text(encoding="utf-8"))["final_step"] == 37

    # 3. Post-Train DPO for 37 steps via TUI state + controller (chained from SFT run).
    state.post_stage_idx = 1  # dpo
    state.post_run_idx = 0  # newest run (SFT)
    state.post_field_index = 2  # Steps
    for key in ("Enter", "Backspace", "Backspace", "3", "7", "Enter"):
        assert state.handle_key(key) is None
    assert state.build_posttrain_config().stage == "dpo"
    assert state.build_posttrain_config().max_steps == 37

    state.post_field_index = len(state.posttrain_fields()) - 1
    assert state.handle_key("Enter") == TUIAction.START_POSTTRAIN
    assert controller.dispatch(TUIAction.START_POSTTRAIN) is False
    controller.wait_for_worker(timeout=90.0)

    dpo_job = state.snapshot_job()
    assert dpo_job.status == "done"
    assert dpo_job.kind == "dpo"
    assert dpo_job.step == 37
    assert dpo_job.max_steps == 37
    assert "(37/37 steps)" in dpo_job.message
    assert dpo_job.run_id is not None
    dpo_run = next(rec for rec in state.runs if rec.paths.run_id == dpo_job.run_id)
    assert dpo_run.final_step == 37
    _, _, _, dpo_meta = load_checkpoint(dpo_run.paths, device="cpu")
    assert dpo_meta["step"] == 37
    assert dpo_meta["stage"] == "dpo"
    assert len(load_metrics_jsonl(dpo_run.paths.metrics_path)) == 37
    assert json.loads(dpo_run.paths.summary_path.read_text(encoding="utf-8"))["final_step"] == 37


_ANSI_TOKEN_RE = re.compile(r"\x1b\[([0-9;?]*[A-Za-z])")


def _replay_pty_screens(raw: bytes, *, rows: int = 30, cols: int = 100) -> list[str]:
    """Reconstruct each rendered screen snapshot from Ratatui's differential ANSI stream."""
    text = raw.decode("utf-8", errors="replace")
    grid = [[" "] * cols for _ in range(rows)]
    row = 0
    col = 0
    snapshots: list[str] = []
    pos = 0

    for match in _ANSI_TOKEN_RE.finditer(text):
        chunk = text[pos : match.start()]
        for ch in chunk:
            if ch == "\r":
                col = 0
            elif ch == "\n":
                row = min(rows - 1, row + 1)
            elif ch.isprintable() and 0 <= row < rows and 0 <= col < cols:
                grid[row][col] = ch
                col += 1

        seq = match.group(1)
        cmd = seq[-1]
        params = seq[:-1]
        if cmd in ("H", "f"):
            parts = params.split(";") if params else []
            row = max(0, min(rows - 1, (int(parts[0]) - 1) if parts and parts[0] else 0))
            col = max(0, min(cols - 1, (int(parts[1]) - 1) if len(parts) > 1 and parts[1] else 0))
        elif cmd == "J" and params in ("", "2"):
            grid = [[" "] * cols for _ in range(rows)]
        elif cmd == "K":
            for c in range(col, cols):
                grid[row][c] = " "
        elif seq == "?25l":
            snapshots.append("\n".join("".join(line) for line in grid))
        pos = match.end()

    return snapshots


def test_ratatui_pty_custom_steps_entry_and_invalid_feedback(tmp_path: Path) -> None:
    # Open Pre-Train (Enter), move down 3x to Steps, test invalid '0' + Enter, Backspace, type '37' + Enter,
    # go Home (Backspace), open Post-Train (Down, Enter), move down 2x to Steps, type '37' + Enter,
    # move up 2x to Stage, Right to DPO, quit with 'q'.
    keys = (
        b"\r",  # Open Pre-Train
        b"\x1b[B",  # Tokenizer
        b"\x1b[B",  # Dataset
        b"\x1b[B",  # Steps
        b"0",  # Direct edit with invalid '0'
        b"\r",  # Reject -> [INVALID]
        b"\x7f",  # Delete '0'
        b"3",
        b"7",
        b"\r",  # Commit 37
        b"\x7f",  # Home
        b"\x1b[B",  # Post-Train menu item
        b"\r",  # Open Post-Train
        b"\x1b[B",  # Base Run
        b"\x1b[B",  # Steps
        b"3",
        b"7",
        b"\r",  # Commit 37
        b"\x1b[A",  # Base Run
        b"\x1b[A",  # Stage
        b"\x1b[C",  # Switch SFT -> DPO
        b"q",  # Quit cleanly
    )
    code, output = _run_app_in_pty(keys, cwd=tmp_path)
    assert code == 0
    screens = _replay_pty_screens(output)
    assert any("[INVALID]" in screen and "positive integer" in screen for screen in screens)
    assert any("Start (37 steps)" in screen and "Step 0/37" in screen for screen in screens)
    assert any("Start SFT (37)" in screen and "Step 0/37" in screen for screen in screens)
    assert any("Start DPO (37)" in screen and "Step 0/37" in screen for screen in screens)
    for seq in _MOUSE_CAPTURE_SEQUENCES:
        assert seq not in output
