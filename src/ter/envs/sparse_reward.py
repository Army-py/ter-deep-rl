"""Variant 2 -- the sparse terminal-only reward wrapper.

See :mod:`ter.envs.reward_variants` for an overview of the five experimental
conditions. Every wrapper modifies *only* the scalar reward returned by
:meth:`step`, leaving the observation and action spaces untouched.
"""

from __future__ import annotations

from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

__all__ = ["SparseRewardWrapper"]


class SparseRewardWrapper(gym.Wrapper):
    """Variant 2 -- removes all dense signal, keeping only a terminal reward.

    The agent receives ``0`` on every non-terminal step. When the episode
    terminates (as opposed to being truncated by a time limit), it receives
    ``+success_reward`` for a successful landing or ``-crash_penalty`` for a
    crash. Success versus crash is inferred from the sign of the original
    terminal reward, which is large and positive (``~+100``) on landing and
    large and negative (``~-100``) on crash.
    """

    def __init__(
        self,
        env: gym.Env,
        success_reward: float = 100.0,
        crash_penalty: float = 100.0,
    ) -> None:
        """Initialise the sparse-reward wrapper.

        Args:
            env: The environment to wrap.
            success_reward: Magnitude of the positive terminal reward.
            crash_penalty: Magnitude of the negative terminal reward.
        """
        super().__init__(env)
        self.success_reward = success_reward
        self.crash_penalty = crash_penalty

    def step(
        self, action: Any
    ) -> tuple[NDArray[np.floating], SupportsFloat, bool, bool, dict[str, Any]]:
        """Step the environment and replace the reward with a sparse signal.

        Args:
            action: The action passed to the underlying environment.

        Returns:
            The ``(obs, reward, terminated, truncated, info)`` tuple with a
            sparsified reward.
        """
        obs, reward, terminated, truncated, info = self.env.step(action)

        if terminated:
            sparse_reward = (
                self.success_reward if float(reward) >= 0.0 else -self.crash_penalty
            )
        else:
            sparse_reward = 0.0

        return obs, sparse_reward, terminated, truncated, info
