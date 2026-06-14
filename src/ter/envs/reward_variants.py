"""Reward-modifying Gymnasium wrappers for the LunarLander environment.

Every wrapper in this package modifies *only* the scalar reward returned by
:meth:`step`. The observation space and action space of the underlying
environment are left untouched, so a single trained policy architecture can be
reused across all reward variants and trajectories remain directly comparable.

The five variants form the experimental conditions of the study, and each one
lives in its own module:

* :class:`~ter.envs.baseline.BaselineWrapper` -- control condition, reward unchanged.
* :class:`~ter.envs.sparse_reward.SparseRewardWrapper` -- only terminal +/-100 reward.
* :class:`~ter.envs.potential_shaping.PotentialShapingWrapper` -- potential-based shaping (policy-invariant).
* :class:`~ter.envs.safety_penalty.SafetyPenaltyWrapper` -- explicit penalties on speed and tilt.
* :class:`~ter.envs.misspecified_reward.MisspecifiedRewardWrapper` -- proximity-only reward inducing hacking.

This module re-exports those classes and provides the :data:`WRAPPERS` registry
and :func:`make_wrapper` factory used to construct a variant by name. The shared
geometry helpers live in :mod:`ter.envs._geometry`.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym

from ter.envs.baseline import BaselineWrapper
from ter.envs.misspecified_reward import MisspecifiedRewardWrapper
from ter.envs.potential_shaping import PotentialShapingWrapper
from ter.envs.safety_penalty import SafetyPenaltyWrapper
from ter.envs.sparse_reward import SparseRewardWrapper

__all__ = [
    "BaselineWrapper",
    "SparseRewardWrapper",
    "PotentialShapingWrapper",
    "SafetyPenaltyWrapper",
    "MisspecifiedRewardWrapper",
    "WRAPPERS",
    "make_wrapper",
]


WRAPPERS: dict[str, type[gym.Wrapper]] = {
    "BaselineWrapper": BaselineWrapper,
    "SparseRewardWrapper": SparseRewardWrapper,
    "PotentialShapingWrapper": PotentialShapingWrapper,
    "SafetyPenaltyWrapper": SafetyPenaltyWrapper,
    "MisspecifiedRewardWrapper": MisspecifiedRewardWrapper,
}
"""Registry mapping wrapper class names (as used in configs) to classes."""


def make_wrapper(
    name: str, env: gym.Env, **kwargs: Any
) -> gym.Wrapper:
    """Instantiate a reward wrapper by class name.

    Args:
        name: The wrapper class name, e.g. ``"BaselineWrapper"``. Must be a key
            of :data:`WRAPPERS`.
        env: The environment to wrap.
        **kwargs: Keyword arguments forwarded to the wrapper constructor.

    Returns:
        The instantiated wrapper around ``env``.

    Raises:
        KeyError: If ``name`` is not a known wrapper.
    """
    if name not in WRAPPERS:
        raise KeyError(
            f"Unknown wrapper '{name}'. Available: {sorted(WRAPPERS)}"
        )

    return WRAPPERS[name](env, **kwargs)
