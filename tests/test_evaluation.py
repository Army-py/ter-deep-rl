"""Tests for environment-specific episode-outcome classification.

These verify that :func:`_episode_outcome` reads the right success/crash
semantics per environment: the sign of the terminal reward for LunarLander, and
truncation-versus-early-termination for the CartPole validation environment.
They run without Box2D and without training.
"""

from __future__ import annotations

import numpy as np
import pytest

from ter.evaluation import steps_to_reward_threshold
from ter.evaluation.evaluate import _episode_outcome


def test_steps_to_reward_threshold_first_crossing() -> None:
    """Returns the timestep of the first evaluation reaching the threshold."""
    history = [
        {"timestep": 50000, "mean_reward": -100.0},
        {"timestep": 100000, "mean_reward": 150.0},
        {"timestep": 150000, "mean_reward": 210.0},
        {"timestep": 200000, "mean_reward": 240.0},
    ]
    assert steps_to_reward_threshold(history, threshold=200.0) == 150000


def test_steps_to_reward_threshold_never_reached() -> None:
    """Returns None when the threshold is never reached."""
    history = [
        {"timestep": 50000, "mean_reward": -100.0},
        {"timestep": 100000, "mean_reward": 80.0},
    ]
    assert steps_to_reward_threshold(history, threshold=200.0) is None


def test_steps_to_reward_threshold_unordered_input() -> None:
    """Sorts by timestep, so input order does not matter."""
    history = [
        {"timestep": 150000, "mean_reward": 210.0},
        {"timestep": 50000, "mean_reward": 205.0},
        {"timestep": 100000, "mean_reward": 150.0},
    ]
    assert steps_to_reward_threshold(history, threshold=200.0) == 50000


def test_lunarlander_success_by_positive_terminal_reward() -> None:
    """A terminating LunarLander episode with positive reward is a success."""
    obs = np.array([0.0, 0.0, 0.3, 0.4, 0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    success, crash, impact = _episode_outcome(
        "LunarLander-v3", last_reward=100.0, terminated=True, truncated=False,
        last_obs=obs,
    )
    assert success and not crash
    assert impact == pytest.approx(0.5)  # hypot(0.3, 0.4)


def test_lunarlander_crash_by_negative_terminal_reward() -> None:
    """A terminating LunarLander episode with negative reward is a crash."""
    obs = np.array([0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    success, crash, impact = _episode_outcome(
        "LunarLander-v3", last_reward=-100.0, terminated=True, truncated=False,
        last_obs=obs,
    )
    assert crash and not success
    assert impact == pytest.approx(5.0)  # hypot(3, 4)


def test_cartpole_success_on_truncation() -> None:
    """CartPole balanced for the full time limit (truncation) is a success."""
    obs = np.array([0.0, 0.0, 0.01, 0.02], dtype=np.float64)
    success, crash, impact = _episode_outcome(
        "CartPole-v1", last_reward=1.0, terminated=False, truncated=True,
        last_obs=obs,
    )
    assert success and not crash
    assert impact == pytest.approx(0.02)  # pole angular velocity magnitude


def test_cartpole_crash_on_early_termination() -> None:
    """CartPole pole falling before the limit (termination) is a crash."""
    obs = np.array([0.0, 0.0, 0.21, -1.5], dtype=np.float64)
    success, crash, impact = _episode_outcome(
        "CartPole-v1", last_reward=1.0, terminated=True, truncated=False,
        last_obs=obs,
    )
    assert crash and not success
    assert impact == pytest.approx(1.5)
