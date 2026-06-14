"""Geometry helpers shared by the reward-variant wrappers.

The LunarLander observation vector is laid out as::

    obs[0] = x position      obs[4] = angle (rad)
    obs[1] = y position      obs[5] = angular velocity
    obs[2] = x velocity      obs[6] = left leg contact (bool)
    obs[3] = y velocity      obs[7] = right leg contact (bool)

The landing pad is always centred at ``(0, 0)`` in observation coordinates.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


def distance_to_pad(obs: NDArray[np.floating]) -> float:
    """Return the Euclidean distance from the lander to the pad at ``(0, 0)``.

    Args:
        obs: A LunarLander observation vector.

    Returns:
        The L2 distance ``sqrt(obs[0]^2 + obs[1]^2)``.
    """
    return float(math.hypot(obs[0], obs[1]))


def speed(obs: NDArray[np.floating]) -> float:
    """Return the L2 norm of the lander's velocity vector.

    Args:
        obs: A LunarLander observation vector.

    Returns:
        The speed ``sqrt(obs[2]^2 + obs[3]^2)``.
    """
    return float(math.hypot(obs[2], obs[3]))
