"""Environment construction and reward-variant wrappers."""

from __future__ import annotations

from typing import Any

import gymnasium as gym

from ter.envs.reward_variants import (
    WRAPPERS,
    BaselineWrapper,
    MisspecifiedRewardWrapper,
    PotentialShapingWrapper,
    SafetyPenaltyWrapper,
    SparseRewardWrapper,
    make_wrapper,
)

__all__ = [
    "BaselineWrapper",
    "SparseRewardWrapper",
    "PotentialShapingWrapper",
    "SafetyPenaltyWrapper",
    "MisspecifiedRewardWrapper",
    "WRAPPERS",
    "make_wrapper",
    "make_env",
]


def make_env(
    env_id: str,
    wrapper: str,
    wrapper_kwargs: dict[str, Any] | None = None,
    seed: int | None = None,
    render_mode: str | None = None,
) -> gym.Env:
    """Build a reward-wrapped environment ready for training or evaluation.

    Args:
        env_id: The base Gymnasium environment id (e.g. ``"LunarLander-v3"``).
        wrapper: Name of the reward wrapper class to apply (a key of
            :data:`WRAPPERS`).
        wrapper_kwargs: Keyword arguments forwarded to the wrapper constructor.
        seed: Optional seed used to seed the action space and the initial reset.
        render_mode: Optional render mode passed to ``gym.make``.

    Returns:
        The base environment wrapped by the requested reward variant.
    """
    base_env = gym.make(env_id, render_mode=render_mode)
    env = make_wrapper(wrapper, base_env, **(wrapper_kwargs or {}))

    if seed is not None:
        env.action_space.seed(seed)
        env.reset(seed=seed)

    return env
