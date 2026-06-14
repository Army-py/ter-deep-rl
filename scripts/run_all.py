"""Run all five reward-variant experiments sequentially.

Usage:
    uv run python scripts/run_all.py
    uv run python scripts/run_all.py --configs-dir experiments/configs
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ter.evaluation import evaluate_policy, save_metrics
from ter.training import load_config, train_from_config

# Run in a meaningful order: control first, then the experimental conditions.
VARIANT_ORDER = ["baseline", "sparse", "shaping", "safety", "misspecified"]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        The parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Train and evaluate all reward variants sequentially."
    )
    parser.add_argument(
        "--configs-dir",
        type=Path,
        default=Path("experiments/configs"),
        help="Directory containing the variant YAML configs.",
    )

    return parser.parse_args()


def main() -> None:
    """Run the full pipeline for every variant and print a summary table."""
    args = parse_args()
    summary: dict[str, dict[str, float]] = {}

    for variant in VARIANT_ORDER:
        config_path = args.configs_dir / f"{variant}.yaml"
        if not config_path.exists():
            print(f"[skip] {config_path} not found")
            continue

        config = load_config(config_path)
        print(f"\n{'=' * 60}\n=== Variant '{variant}' ===\n{'=' * 60}")

        model, model_path = train_from_config(config)
        metrics = evaluate_policy(
            model,
            env_id=config["env_id"],
            n_eval_episodes=int(config["n_eval_episodes"]),
            seed=int(config["seed"]),
        )
        save_metrics(metrics, Path(model_path).parent / "metrics.json")
        summary[variant] = metrics

    print(f"\n{'=' * 60}\n=== Summary ===\n{'=' * 60}")
    for variant, metrics in summary.items():
        print(
            f"{variant:>14} | reward={metrics['mean_reward']:8.1f} "
            f"| success={metrics['success_rate']:.2f} "
            f"| crash={metrics['crash_rate']:.2f} "
            f"| impact_v={metrics['mean_impact_velocity']:.3f}"
        )


if __name__ == "__main__":
    main()
