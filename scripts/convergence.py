"""Compute each variant's convergence speed from its evaluation history.

Convergence speed is operationalised as the number of training steps needed for
the mean reward to first reach LunarLander's conventional "solved" threshold of
200 (see :func:`ter.evaluation.steps_to_reward_threshold`). The per-evaluation
histories are read from ``results/<variant>/metrics_history.json`` (written by
the training callback), so no retraining is required.

Usage:
    uv run python scripts/convergence.py
    uv run python scripts/convergence.py --threshold 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ter.evaluation import steps_to_reward_threshold
from ter.evaluation.evaluate import SOLVED_REWARD_THRESHOLD

VARIANTS = ["baseline", "sparse", "shaping", "safety", "misspecified"]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        The parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Report convergence speed (steps to reach the reward threshold)."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory holding the per-variant result folders.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=SOLVED_REWARD_THRESHOLD,
        help="Mean-reward threshold defining convergence (default: 200).",
    )

    return parser.parse_args()


def main() -> None:
    """Print and save the convergence step of each variant."""
    args = parse_args()
    steps: dict[str, int | None] = {}

    print(f"Convergence = steps to reach mean reward >= {args.threshold:.0f}\n")
    for variant in VARIANTS:
        history_path = args.results_dir / variant / "metrics_history.json"
        if not history_path.exists():
            print(f"[skip] {history_path} not found")
            continue
        history = json.loads(history_path.read_text())
        step = steps_to_reward_threshold(history, args.threshold)
        steps[variant] = step
        shown = f"{step:>7d} pas" if step is not None else "non atteint"
        print(f"{variant:>14} : {shown}")

    out_path = args.results_dir / "convergence.json"
    out_path.write_text(
        json.dumps({"threshold": args.threshold, "steps": steps}, indent=2)
    )
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
