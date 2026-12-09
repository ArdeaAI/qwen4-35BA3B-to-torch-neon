"""Unit, controller, and real PTY integration tests for the Ratatui TUI."""

import fcntl
import os
import pty
import select
import struct
import subprocess
import sys
import termios
import time
from pathlib import Path

import pytest

from qwentorch.config import PretrainConfig
from qwentorch.main import main as app_main
from qwentorch.tui.app import TUIController, run_tui
from qwentorch.tui.state import Screen, TUIAction, TUIState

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
