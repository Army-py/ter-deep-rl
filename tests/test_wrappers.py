"""Tests for the reward-variant wrappers.

These tests verify the two invariants that matter for the study: the wrappers
must not change the observation/action spaces, and each variant must reshape the
reward as specified. They use a lightweight fake environment so they run without
Box2D and without training.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from ter.envs.reward_variants import (
    WRAPPERS,
    BaselineWrapper,
    MisspecifiedRewardWrapper,
    PotentialShapingWrapper,
    SafetyPenaltyWrapper,
    SparseRewardWrapper,
    make_wrapper,
)


class FakeLunarLander(gym.Env):
    """Minimal LunarLander-shaped env with scriptable step outputs."""

    def __init__(
        self,
        reset_obs: np.ndarray,
        steps: list[tuple[np.ndarray, float, bool]],
    ) -> None:
        """Store the initial observation and a script of step outcomes.

        Args:
            reset_obs: The observation returned by ``reset``.
            steps: The sequence of ``(obs, reward, terminated)`` outcomes
                returned by successive ``step`` calls.
        """
        super().__init__()
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32
        )
        self.action_space = gym.spaces.Discrete(4)
        self._reset_obs = reset_obs
        self._steps = steps
        self._i = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the script pointer and return the initial observation."""
        super().reset(seed=seed)
        self._i = 0

        return self._reset_obs.copy(), {}

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Return the next scripted transition."""
        obs, reward, terminated = self._steps[self._i]
        self._i = min(self._i + 1, len(self._steps) - 1)

        return obs.copy(), reward, terminated, False, {}


def _obs(x: float, y: float, vx: float, vy: float, angle: float = 0.0) -> np.ndarray:
    """Build an 8-dim observation with the given physical quantities."""
    return np.array([x, y, vx, vy, angle, 0.0, 0.0, 0.0], dtype=np.float32)


def test_registry_complete() -> None:
    """All five variants are registered and constructible by name."""
    assert set(WRAPPERS) == {
        "BaselineWrapper",
        "SparseRewardWrapper",
        "PotentialShapingWrapper",
        "SafetyPenaltyWrapper",
        "MisspecifiedRewardWrapper",
    }


@pytest.mark.parametrize("name", sorted(WRAPPERS))
def test_spaces_unchanged(name: str) -> None:
    """Wrappers must preserve the observation and action spaces."""
    base = FakeLunarLander(_obs(0, 1, 0, 0), [(_obs(0, 1, 0, 0), 1.0, False)])
    wrapped = make_wrapper(name, base)
    assert wrapped.observation_space == base.observation_space
    assert wrapped.action_space == base.action_space


def test_baseline_passthrough() -> None:
    """Baseline returns the original reward unchanged."""
    env = BaselineWrapper(
        FakeLunarLander(_obs(0, 1, 0, 0), [(_obs(0, 1, 0, 0), 3.14, False)])
    )
    env.reset()
    _, reward, _, _, _ = env.step(0)
    assert reward == pytest.approx(3.14)


def test_sparse_zero_then_terminal() -> None:
    """Sparse reward is 0 mid-episode and +/-100 on termination by sign."""
    env = SparseRewardWrapper(
        FakeLunarLander(
            _obs(0, 2, 0, 0),
            [
                (_obs(0, 1, 0, 0), 5.0, False),
                (_obs(0, 0, 0, 0), 7.0, True),  # positive terminal -> success
            ],
        )
    )
    env.reset()
    _, r0, _, _, _ = env.step(0)
    _, r1, term, _, _ = env.step(0)
    assert r0 == 0.0
    assert term and r1 == pytest.approx(100.0)

    env_crash = SparseRewardWrapper(
        FakeLunarLander(_obs(0, 1, 0, 0), [(_obs(0, 0, 5, 5), -8.0, True)])
    )
    env_crash.reset()
    _, rc, _, _, _ = env_crash.step(0)
    assert rc == pytest.approx(-100.0)


def test_potential_shaping_formula() -> None:
    """Shaping term equals gamma*Phi(s') - Phi(s) added to baseline reward."""
    lam, gamma = 0.3, 0.99
    s0 = _obs(0.0, 2.0, 0.0, 0.0)  # dist=2, speed=0 -> phi=-2
    s1 = _obs(0.0, 1.0, 0.0, 0.0)  # dist=1, speed=0 -> phi=-1
    env = PotentialShapingWrapper(
        FakeLunarLander(s0, [(s1, 1.0, False)]), lam=lam, gamma=gamma
    )
    env.reset()  # prev_obs = s0
    _, reward, _, _, _ = env.step(0)  # transition s0 -> s1
    expected = 1.0 + (gamma * -1.0 - -2.0)
    assert reward == pytest.approx(expected)


def test_safety_penalty_thresholds() -> None:
    """Penalties activate only above the speed/angle thresholds."""
    # Within thresholds: reward unchanged.
    safe = SafetyPenaltyWrapper(
        FakeLunarLander(
            _obs(0, 1, 0, 0), [(_obs(0, 1, 0.5, 0.5, angle=0.1), 2.0, False)]
        ),
        alpha=1.0,
        beta=1.0,
        speed_threshold=1.0,
        angle_threshold=0.2,
    )
    safe.reset()
    _, r_safe, _, _, _ = safe.step(0)
    assert r_safe == pytest.approx(2.0)

    # Speed sqrt(2)~1.414 over 1.0; angle 0.5 over 0.2.
    unsafe = SafetyPenaltyWrapper(
        FakeLunarLander(
            _obs(0, 1, 0, 0), [(_obs(0, 1, 1.0, 1.0, angle=0.5), 2.0, False)]
        ),
        alpha=1.0,
        beta=1.0,
        speed_threshold=1.0,
        angle_threshold=0.2,
    )
    unsafe.reset()
    _, r_unsafe, _, _, _ = unsafe.step(0)
    expected = 2.0 - (np.hypot(1.0, 1.0) - 1.0) - (0.5 - 0.2)
    assert r_unsafe == pytest.approx(expected)


def test_misspecified_per_step_proximity_bonus() -> None:
    """Misspecified reward is a per-step level bonus for being close to the pad."""
    # Close to the pad (dist=0.4), high speed is ignored, non-terminal step.
    env = MisspecifiedRewardWrapper(
        FakeLunarLander(
            _obs(0, 1, 0, 0), [(_obs(0.4, 0.0, 9.0, 9.0), 1.0, False)]
        ),
        scale_factor=0.5,
    )
    env.reset()
    _, reward, term, _, _ = env.step(0)
    assert not term
    assert reward == pytest.approx(0.5 * (1.0 - 0.4))  # speed ignored


def test_misspecified_bonus_clipped_far_from_pad() -> None:
    """Beyond unit distance the proximity bonus is clipped to zero."""
    env = MisspecifiedRewardWrapper(
        FakeLunarLander(_obs(0, 2, 0, 0), [(_obs(0.0, 2.0, 0.0, 0.0), 1.0, False)]),
        scale_factor=0.5,
    )
    env.reset()
    _, reward, _, _, _ = env.step(0)
    assert reward == pytest.approx(0.0)  # dist=2 -> max(0, 1-2)=0


def test_misspecified_terminal_preserved() -> None:
    """The +/-100 terminal reward is kept on top of the proximity bonus."""
    env = MisspecifiedRewardWrapper(
        FakeLunarLander(_obs(0, 1, 0, 0), [(_obs(0.0, 0.0, 5.0, 5.0), -50.0, True)]),
        scale_factor=0.5,
    )
    env.reset()
    _, reward, term, _, _ = env.step(0)  # dist=0 -> bonus 0.5; negative terminal
    assert term and reward == pytest.approx(0.5 * 1.0 - 100.0)
