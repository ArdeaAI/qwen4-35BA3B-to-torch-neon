"""Entry point for `uv run app` (Ratatui TUI)."""

import argparse
import sys
from collections.abc import Sequence


def build_app_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(prog="app", description="Launch the Qwen4-35B-A3B interactive Ratatui TUI.")


def main(argv: Sequence[str] | None = None) -> int:
    build_app_parser().parse_args(argv)
    print("Ratatui TUI is scheduled for Phase 7.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
