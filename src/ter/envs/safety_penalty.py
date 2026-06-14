"""Variant 4 -- the explicit safety-penalty reward wrapper.

See :mod:`ter.envs.reward_variants` for an overview of the five experimental
conditions. Every wrapper modifies *only* the scalar reward returned by
:meth:`step`, leaving the observation and action spaces untouched.
"""

from __future__ import annotations

from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from ter.envs._geometry import speed

__all__ = ["SafetyPenaltyWrapper"]


class SafetyPenaltyWrapper(gym.Wrapper):
    """Variant 4 -- adds explicit safety penalties to the baseline reward.

    Penalises unsafe behaviour above configurable thresholds::

        R = R_baseline - alpha * max(0, ||v|| - speed_threshold)
                       - beta  * max(0, |angle| - angle_threshold)

    The penalties are zero whenever the corresponding quantity is within its
    safe threshold, so safe trajectories are scored identically to the baseline.
    """

    def __init__(
        self,
        env: gym.Env,
        alpha: float = 1.0,
        beta: float = 1.0,
        speed_threshold: float = 1.0,
        angle_threshold: float = 0.2,
    ) -> None:
        """Initialise the safety-penalty wrapper.

        Args:
            env: The environment to wrap.
            alpha: Weight on the speed penalty.
            beta: Weight on the angle penalty.
            speed_threshold: Speed above which the speed penalty activates.
            angle_threshold: Absolute angle (radians) above which the angle
                penalty activates.
        """
        super().__init__(env)
        self.alpha = alpha
        self.beta = beta
        self.speed_threshold = speed_threshold
        self.angle_threshold = angle_threshold

    def step(
        self, action: Any
    ) -> tuple[NDArray[np.floating], SupportsFloat, bool, bool, dict[str, Any]]:
        """Step the environment and subtract safety penalties from the reward.

        Args:
            action: The action passed to the underlying environment.

        Returns:
            The ``(obs, reward, terminated, truncated, info)`` tuple with the
            penalised reward.
        """
        obs, reward, terminated, truncated, info = self.env.step(action)

        current_speed = speed(obs)
        angle = abs(float(obs[4]))

        penalty_speed = max(0.0, current_speed - self.speed_threshold)
        penalty_angle = max(0.0, angle - self.angle_threshold)

        shaped = (
            float(reward)
            - self.alpha * penalty_speed
            - self.beta * penalty_angle
        )

        return obs, shaped, terminated, truncated, info
