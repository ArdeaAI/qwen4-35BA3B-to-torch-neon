"""Entry point for `uv run app` (Ratatui TUI)."""

import argparse
from collections.abc import Sequence

from qwentorch.tui.app import run_tui


def build_app_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(prog="app", description="Launch the Qwen4-35B-A3B interactive Ratatui TUI.")


def main(argv: Sequence[str] | None = None) -> int:
    build_app_parser().parse_args(argv)
    return run_tui()


if __name__ == "__main__":
    raise SystemExit(main())
