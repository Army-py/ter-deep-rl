"""Variant 1 -- the baseline (control) reward wrapper.

See :mod:`ter.envs.reward_variants` for an overview of the five experimental
conditions. Every wrapper modifies *only* the scalar reward returned by
:meth:`step`, leaving the observation and action spaces untouched.
"""

from __future__ import annotations

from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

__all__ = ["BaselineWrapper"]


class BaselineWrapper(gym.Wrapper):
    """Variant 1 -- control condition that passes the reward through unchanged.

    This wrapper exists so that every experimental condition is created through
    the same code path; it performs no reward modification whatsoever.
    """

    def step(
        self, action: Any
    ) -> tuple[NDArray[np.floating], SupportsFloat, bool, bool, dict[str, Any]]:
        """Step the environment, returning the unmodified reward.

        Args:
            action: The action passed to the underlying environment.

        Returns:
            The ``(obs, reward, terminated, truncated, info)`` tuple as produced
            by the wrapped environment.
        """
        return self.env.step(action)
