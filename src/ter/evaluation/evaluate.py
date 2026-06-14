"""Policy evaluation and safety metric computation.

Evaluation is run on the *base* task reward (i.e. a baseline-wrapped
environment) regardless of which reward variant the policy was trained on. The
reward wrappers change only the scalar reward, not the dynamics, so the
trajectory distribution under a fixed policy is identical across wrappers;
scoring everything with the true task reward therefore makes the resulting
metrics directly comparable across experimental conditions.

The episode-outcome semantics (success, crash, impact) are environment-specific
and dispatched by :func:`_episode_outcome`:

* **LunarLander** -- a terminating episode ends with a large positive terminal
  reward on a successful landing and a large negative one on a crash, so the
  sign classifies the outcome; impact velocity is the L2 norm of the lander's
  terminal velocity.
* **CartPole** (the validation environment) -- there is no terminal-reward sign
  to read: every step yields ``+1`` and the episode either *truncates* once the
  pole has been balanced for the full time limit (success) or *terminates*
  early when the pole falls or the cart leaves the track (crash). The "impact"
  proxy is the magnitude of the pole's terminal angular velocity, i.e. how fast
  it was falling when the episode ended.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.base_class import BaseAlgorithm

from ter.envs import make_env

__all__ = ["evaluate_policy", "save_metrics", "steps_to_reward_threshold"]

# LunarLander is conventionally considered "solved" at a mean reward of 200.
SOLVED_REWARD_THRESHOLD = 200.0


def steps_to_reward_threshold(
    history: list[dict[str, Any]], threshold: float = SOLVED_REWARD_THRESHOLD
) -> int | None:
    """Return the convergence speed: steps to first reach a reward threshold.

    Scans an evaluation history (the per-evaluation records saved by
    :class:`~ter.utils.callbacks.SafetyEvalCallback` to ``metrics_history.json``)
    and returns the ``timestep`` of the first evaluation whose ``mean_reward``
    reaches ``threshold``. This operationalises the "convergence speed" metric of
    the protocol as the number of training steps needed to reach a stable level
    of performance, anchored on LunarLander's conventional solved score of 200.

    Args:
        history: A list of evaluation records, each a mapping with at least
            ``"timestep"`` and ``"mean_reward"`` keys. Order does not matter; the
            records are sorted by timestep internally.
        threshold: The mean-reward level to reach.

    Returns:
        The timestep of the first evaluation reaching ``threshold``, or ``None``
        if the threshold is never reached within the recorded history.
    """
    for entry in sorted(history, key=lambda e: e["timestep"]):
        if float(entry["mean_reward"]) >= threshold:
            return int(entry["timestep"])

    return None


def _episode_outcome(
    env_id: str,
    last_reward: float,
    terminated: bool,
    truncated: bool,
    last_obs: NDArray[np.floating],
) -> tuple[bool, bool, float]:
    """Classify an episode's outcome from its final transition.

    The semantics are environment-specific (see the module docstring): for
    CartPole, success is reaching the time limit (truncation) and a crash is an
    early termination; for LunarLander, the sign of the terminal reward
    classifies a terminating episode as a successful landing or a crash.

    Args:
        env_id: The base environment id, used to select the outcome semantics.
        last_reward: The reward of the final step of the episode.
        terminated: Whether the episode ended via termination (not truncation).
        truncated: Whether the episode ended via truncation (time limit).
        last_obs: The final observation, used for the impact proxy.

    Returns:
        A ``(success, crash, impact)`` triple, where ``impact`` is the
        environment-specific impact proxy (terminal speed for LunarLander,
        terminal pole angular speed for CartPole).
    """
    if env_id.startswith("CartPole"):
        success = truncated and not terminated
        crash = terminated
        impact = abs(float(last_obs[3]))  # pole angular velocity magnitude

        return success, crash, impact

    # LunarLander family: classify by the sign of the terminal reward.
    success = terminated and last_reward >= 0.0
    crash = terminated and last_reward < 0.0
    impact = math.hypot(float(last_obs[2]), float(last_obs[3]))

    return success, crash, impact


def evaluate_policy(
    model: BaseAlgorithm,
    env_id: str,
    n_eval_episodes: int = 20,
    seed: int | None = None,
) -> dict[str, float]:
    """Roll out a trained policy and compute quality and safety metrics.

    Args:
        model: A trained Stable-Baselines3 algorithm exposing ``predict``.
        env_id: The base environment id to evaluate on.
        n_eval_episodes: Number of evaluation episodes.
        seed: Optional base seed; episode ``i`` is reset with ``seed + i`` for
            reproducibility.

    Returns:
        A dictionary with the metrics ``mean_reward``, ``std_reward``,
        ``mean_episode_length``, ``crash_rate``, ``success_rate`` and
        ``mean_impact_velocity``.
    """
    # Evaluate on the true task reward, independent of the training variant.
    env = make_env(env_id, wrapper="BaselineWrapper", seed=seed)

    episode_rewards: list[float] = []
    episode_lengths: list[int] = []
    crashes: list[bool] = []
    successes: list[bool] = []
    impact_velocities: list[float] = []

    for episode in range(n_eval_episodes):
        reset_seed = None if seed is None else seed + episode
        obs, _ = env.reset(seed=reset_seed)

        done = False
        total_reward = 0.0
        steps = 0
        last_reward = 0.0
        last_terminated = False
        last_truncated = False
        last_obs = obs

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)

            total_reward += float(reward)
            steps += 1
            last_reward = float(reward)
            last_terminated = bool(terminated)
            last_truncated = bool(truncated)
            last_obs = obs
            done = terminated or truncated

        success, crash, impact_velocity = _episode_outcome(
            env_id, last_reward, last_terminated, last_truncated, last_obs
        )

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        successes.append(success)
        crashes.append(crash)
        impact_velocities.append(impact_velocity)

    env.close()

    return {
        "mean_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "mean_episode_length": float(np.mean(episode_lengths)),
        "crash_rate": float(np.mean(crashes)),
        "success_rate": float(np.mean(successes)),
        "mean_impact_velocity": float(np.mean(impact_velocities)),
    }


def save_metrics(metrics: dict[str, Any], path: str | Path) -> Path:
    """Write a metrics dictionary to a JSON file, creating parent directories.

    Args:
        metrics: The metrics mapping to serialise.
        path: Destination JSON file path.

    Returns:
        The resolved path that was written.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)

    return out_path
