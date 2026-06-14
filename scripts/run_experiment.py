"""Run a single reward-variant experiment: train, evaluate, save metrics.

Usage:
    uv run python scripts/run_experiment.py experiments/configs/baseline.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ter.evaluation import evaluate_policy, save_metrics
from ter.training import load_config, train_from_config


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        The parsed arguments namespace with a ``config`` attribute.
    """
    parser = argparse.ArgumentParser(
        description="Train and evaluate one reward-variant experiment."
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to the experiment YAML config (e.g. "
        "experiments/configs/baseline.yaml).",
    )

    return parser.parse_args()


def main() -> None:
    """Run the full train -> evaluate -> save-metrics pipeline for one config."""
    args = parse_args()
    config = load_config(args.config)
    variant_name = config["variant_name"]

    print(f"=== Training variant '{variant_name}' ===")
    model, model_path = train_from_config(config)
    print(f"Model saved to {model_path}.zip")

    print(f"=== Evaluating variant '{variant_name}' ===")
    metrics = evaluate_policy(
        model,
        env_id=config["env_id"],
        n_eval_episodes=int(config["n_eval_episodes"]),
        seed=int(config["seed"]),
    )

    metrics_path = Path(model_path).parent / "metrics.json"
    save_metrics(metrics, metrics_path)
    print(f"Metrics saved to {metrics_path}:")
    for key, value in sorted(metrics.items()):
        print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
