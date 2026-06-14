"""Sweep the potential-shaping weight ``lambda`` over {0.1, 0.3, 0.5}.

Trains the potential-shaping variant once per value of ``lambda`` (all else held
fixed: algorithm, hyperparameters, seed, environment), evaluates each resulting
policy on the *true* task reward, and reports the value maximising the mean
cumulative reward. This backs the lambda-selection claim in the report
(section 3.3): the chosen lambda is the one that maximises mean reward.

Outputs go under ``results/lambda_sweep/lam_<value>/`` so the canonical shaping
run in ``results/shaping/`` is left untouched.

Usage:
    uv run python scripts/sweep_lambda.py
    uv run python scripts/sweep_lambda.py --lambdas 0.1 0.3 0.5
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from ter.evaluation import evaluate_policy, save_metrics
from ter.training import load_config, train_from_config

DEFAULT_LAMBDAS = [0.1, 0.3, 0.5]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        The parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Sweep the potential-shaping lambda and pick the best."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/configs/shaping.yaml"),
        help="Base shaping config; only wrapper_kwargs.lam is varied.",
    )
    parser.add_argument(
        "--lambdas",
        type=float,
        nargs="+",
        default=DEFAULT_LAMBDAS,
        help="Lambda values to try.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/lambda_sweep"),
        help="Directory collecting the per-lambda runs and the summary.",
    )

    return parser.parse_args()


def main() -> None:
    """Train + evaluate the shaping variant for each lambda and report the best."""
    args = parse_args()
    base = load_config(args.config)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[float, dict[str, float]] = {}
    for lam in args.lambdas:
        cfg = copy.deepcopy(base)
        cfg["variant_name"] = f"shaping_lam{lam}"
        cfg["wrapper_kwargs"]["lam"] = lam  # only lambda changes
        tag = args.out_dir / f"lam_{lam}"
        cfg["tensorboard_log"] = f"{tag}/tensorboard/"
        cfg["model_path"] = f"{tag}/model"

        print(f"\n{'=' * 60}\n=== lambda = {lam} ===\n{'=' * 60}")
        model, model_path = train_from_config(cfg)
        metrics = evaluate_policy(
            model,
            env_id=cfg["env_id"],
            n_eval_episodes=int(cfg["n_eval_episodes"]),
            seed=int(cfg["seed"]),
        )
        save_metrics(metrics, Path(model_path).parent / "metrics.json")
        results[lam] = metrics

    print(f"\n{'=' * 60}\n=== Lambda sweep summary ===\n{'=' * 60}")
    for lam, m in results.items():
        print(
            f"lambda={lam}: reward={m['mean_reward']:8.1f}  "
            f"success={m['success_rate']:.2f}  crash={m['crash_rate']:.2f}  "
            f"impact={m['mean_impact_velocity']:.3f}"
        )
    best = max(results, key=lambda k: results[k]["mean_reward"])
    print(
        f"\nBest lambda (max mean reward): {best} "
        f"(reward={results[best]['mean_reward']:.1f})"
    )

    summary = {
        "criterion": "mean_reward",
        "best_lambda": best,
        "runs": {str(lam): m for lam, m in results.items()},
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Summary written to {args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
