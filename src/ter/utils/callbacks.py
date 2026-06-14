"""Custom Stable-Baselines3 callbacks for safety-aware evaluation logging."""

from __future__ import annotations

import json
from pathlib import Path

from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback

from ter.evaluation import evaluate_policy

__all__ = ["SafetyEvalCallback"]


class SafetyEvalCallback(BaseCallback):
    """Periodically evaluate the policy and log safety metrics to TensorBoard.

    Every ``eval_freq`` environment steps the current policy is rolled out on
    the true task reward and the following quantities are recorded under the
    ``eval/`` namespace: ``mean_reward``, ``crash_rate``, ``success_rate`` and
    ``mean_impact_velocity``. This lets the safety profile of the policy be
    tracked over the course of training, not just at the end.

    If ``history_path`` is given, each evaluation is also appended (tagged with
    its ``timestep``) to a JSON array on disk, rewritten after every evaluation
    so a partial history survives an interrupted run.
    """

    def __init__(
        self,
        env_id: str,
        n_eval_episodes: int = 20,
        eval_freq: int = 25_000,
        seed: int | None = None,
        history_path: str | Path | None = None,
        verbose: int = 0,
    ) -> None:
        """Initialise the callback.

        Args:
            env_id: Base environment id to evaluate on.
            n_eval_episodes: Number of episodes per evaluation.
            eval_freq: Evaluate every this many calls to the underlying
                environment(s); compared against ``self.num_timesteps``.
            seed: Base seed for evaluation rollouts.
            history_path: Optional path to a JSON file collecting the metrics of
                every evaluation over training. Disabled when ``None``.
            verbose: Verbosity level passed to the base callback.
        """
        super().__init__(verbose)
        self.env_id = env_id
        self.n_eval_episodes = n_eval_episodes
        self.eval_freq = eval_freq
        self.seed = seed
        self.history_path = Path(history_path) if history_path is not None else None
        self.history: list[dict[str, float]] = []
        self._last_eval_step = 0

    def _write_history(self) -> None:
        """Persist the accumulated evaluation history to ``history_path``."""
        if self.history_path is None:
            return
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("w", encoding="utf-8") as handle:
            json.dump(self.history, handle, indent=2)

    def _run_eval(self) -> None:
        """Evaluate the current policy and record metrics to the logger."""
        assert isinstance(self.model, BaseAlgorithm)
        metrics = evaluate_policy(
            self.model,
            env_id=self.env_id,
            n_eval_episodes=self.n_eval_episodes,
            seed=self.seed,
        )
        for key in (
            "mean_reward",
            "crash_rate",
            "success_rate",
            "mean_impact_velocity",
        ):
            self.logger.record(f"eval/{key}", metrics[key])
        # Anchor the recorded values to the current timestep on the next dump.
        self.logger.dump(self.num_timesteps)

        self.history.append({"timestep": int(self.num_timesteps), **metrics})
        self._write_history()

        if self.verbose:
            print(
                f"[SafetyEvalCallback] step={self.num_timesteps} "
                f"mean_reward={metrics['mean_reward']:.1f} "
                f"crash_rate={metrics['crash_rate']:.2f} "
                f"success_rate={metrics['success_rate']:.2f} "
                f"mean_impact_velocity={metrics['mean_impact_velocity']:.3f}"
            )

    def _on_step(self) -> bool:
        """Trigger an evaluation when enough steps have elapsed.

        Returns:
            ``True`` to continue training.
        """
        if self.num_timesteps - self._last_eval_step >= self.eval_freq:
            self._last_eval_step = self.num_timesteps
            self._run_eval()

        return True
