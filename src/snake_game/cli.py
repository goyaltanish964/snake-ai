"""Command-line entry point."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from .game import MAX_SIZE, MIN_SIZE

MIN_SPEED_MS = 50
MAX_SPEED_MS = 600


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="snake-game",
        description="Snake with only two controls: turn left and turn right.",
    )
    p.add_argument("--cols", type=int, default=15, help=f"grid columns ({MIN_SIZE}-{MAX_SIZE}, default 15)")
    p.add_argument("--rows", type=int, default=15, help=f"grid rows ({MIN_SIZE}-{MAX_SIZE}, default 15)")
    p.add_argument("--speed", type=int, default=180, help=f"milliseconds per step ({MIN_SPEED_MS}-{MAX_SPEED_MS}, default 180; lower is faster)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    for name in ("cols", "rows"):
        if not MIN_SIZE <= getattr(args, name) <= MAX_SIZE:
            parser.error(f"--{name} must be between {MIN_SIZE} and {MAX_SIZE}")
    if not MIN_SPEED_MS <= args.speed <= MAX_SPEED_MS:
        parser.error(f"--speed must be between {MIN_SPEED_MS} and {MAX_SPEED_MS}")

    try:
        from .ui import run
    except ImportError:
        parser.exit(1, "tkinter is not installed. On Debian/Ubuntu: sudo apt install python3-tk\n")

    run(args.cols, args.rows, args.speed)
    return 0
