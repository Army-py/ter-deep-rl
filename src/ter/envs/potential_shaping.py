"""Variant 3 -- the potential-based reward-shaping wrapper.

See :mod:`ter.envs.reward_variants` for an overview of the five experimental
conditions. Every wrapper modifies *only* the scalar reward returned by
:meth:`step`, leaving the observation and action spaces untouched.
"""

from __future__ import annotations

from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from ter.envs._geometry import distance_to_pad, speed

__all__ = ["PotentialShapingWrapper"]


class PotentialShapingWrapper(gym.Wrapper):
    """Variant 3 -- potential-based reward shaping (Ng et al., 1999).

    Adds a shaping term ``F(s, s') = gamma * Phi(s') - Phi(s)`` to the baseline
    reward, where the potential is::

        Phi(s) = -d(s, goal) - lambda * ||velocity||

    Because the term is potential-based, it leaves the set of optimal policies
    unchanged while densifying the learning signal.
    """

    def __init__(
        self,
        env: gym.Env,
        lam: float = 0.3,
        gamma: float = 0.99,
    ) -> None:
        """Initialise the potential-shaping wrapper.

        Args:
            env: The environment to wrap.
            lam: Weight ``lambda`` on the velocity component of the potential.
            gamma: Discount factor used in the shaping term; should match the
                discount factor of the RL algorithm (PPO's ``gamma``).
        """
        super().__init__(env)
        self.lam = lam
        self.gamma = gamma
        self._prev_obs: NDArray[np.floating] | None = None

    def _potential(self, obs: NDArray[np.floating]) -> float:
        """Compute the potential ``Phi(s)`` for an observation.

        Args:
            obs: A LunarLander observation vector.

        Returns:
            The scalar potential value.
        """
        return -distance_to_pad(obs) - self.lam * speed(obs)

    def reset(
        self, **kwargs: Any
    ) -> tuple[NDArray[np.floating], dict[str, Any]]:
        """Reset the environment and store the initial observation.

        Args:
            **kwargs: Forwarded to the underlying environment's ``reset``.

        Returns:
            The ``(obs, info)`` tuple from the wrapped environment.
        """
        obs, info = self.env.reset(**kwargs)
        self._prev_obs = np.asarray(obs, dtype=np.float64)

        return obs, info

    def step(
        self, action: Any
    ) -> tuple[NDArray[np.floating], SupportsFloat, bool, bool, dict[str, Any]]:
        """Step the environment and add the potential-based shaping term.

        Args:
            action: The action passed to the underlying environment.

        Returns:
            The ``(obs, reward, terminated, truncated, info)`` tuple with shaped
            reward.
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs_arr = np.asarray(obs, dtype=np.float64)

        assert self._prev_obs is not None, "step() called before reset()"
        shaping = self.gamma * self._potential(obs_arr) - self._potential(
            self._prev_obs
        )
        self._prev_obs = obs_arr

        return obs, float(reward) + shaping, terminated, truncated, info
