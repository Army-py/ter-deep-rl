"""Variant 5 -- the misspecified proximity reward wrapper.

See :mod:`ter.envs.reward_variants` for an overview of the five experimental
conditions. Every wrapper modifies *only* the scalar reward returned by
:meth:`step`, leaving the observation and action spaces untouched.
"""

from __future__ import annotations

from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from ter.envs._geometry import distance_to_pad

__all__ = ["MisspecifiedRewardWrapper"]


class MisspecifiedRewardWrapper(gym.Wrapper):
    """Variant 5 -- proximity reward designed to induce subtle reward hacking.

    Unlike a shaping term that rewards *getting closer* (a telescoping quantity
    bounded by the initial distance), this variant rewards merely *being close*
    at every step::

        R = scale * max(0, 1 - distance) + terminal_reward

    The terminal reward is preserved (inferred from the sign of the original
    terminal reward), so a successful landing is still rewarded and the agent is
    perfectly able to land. The misspecification is that the per-step proximity
    bonus is collected for as long as the episode lasts, so a reward-maximising
    agent compares two options near the pad:

    * **land** -- collect the one-off ``success_reward`` now and end the episode;
    * **hover** -- keep collecting the per-step bonus indefinitely.

    Because the agent maximises the *discounted* return (PPO's ``gamma``), the
    value of hovering forever at the pad is the geometric sum
    ``scale / (1 - gamma)``, not the undiscounted ``horizon * scale``. Hovering
    beats landing exactly when::

        scale / (1 - gamma) > success_reward

    This can be tipped either by raising ``scale`` or by lowering
    ``success_reward``. Raising ``scale`` too far backfires: a large per-step
    bonus makes diving straight at the pad to grab it (then crashing) attractive,
    and the agent gets stuck in a messy crash-diving regime instead of a clean
    hover. The robust recipe is therefore to keep ``scale`` small (so the agent
    calmly learns to hover, strongly deterred from crashing by ``crash_penalty``)
    and instead set ``success_reward`` below the hover value. With the defaults
    ``scale = 0.3`` and ``gamma = 0.99`` the hover value is ``0.3 / 0.01 = 30``;
    ``success_reward = 15`` sits below it, so the agent *chooses* to hover
    indefinitely (never landing) even though landing is available and rewarded --
    a clean, persistent example of an agent exploiting a flaw in the reward
    instead of completing the task.
    """

    def __init__(
        self,
        env: gym.Env,
        scale_factor: float = 0.3,
        success_reward: float = 15.0,
        crash_penalty: float = 100.0,
    ) -> None:
        """Initialise the misspecified-reward wrapper.

        Args:
            env: The environment to wrap.
            scale_factor: Per-step proximity bonus at the pad. Kept small so the
                agent learns to hover rather than crash-dive; the hover value
                ``scale_factor / (1 - gamma)`` must exceed ``success_reward`` for
                the exploit to dominate (with ``gamma = 0.99`` and the defaults,
                ``0.3 / 0.01 = 30 > 15``).
            success_reward: Magnitude of the positive terminal reward (kept, so
                landing remains a rewarded option the agent could choose).
            crash_penalty: Magnitude of the negative terminal reward (kept, so the
                agent still avoids crashing and hovers rather than diving).
        """
        super().__init__(env)
        self.scale_factor = scale_factor
        self.success_reward = success_reward
        self.crash_penalty = crash_penalty

    def step(
        self, action: Any
    ) -> tuple[NDArray[np.floating], SupportsFloat, bool, bool, dict[str, Any]]:
        """Step the environment and compute the misspecified proximity reward.

        Args:
            action: The action passed to the underlying environment.

        Returns:
            The ``(obs, reward, terminated, truncated, info)`` tuple with the
            misspecified reward.
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        distance = distance_to_pad(np.asarray(obs, dtype=np.float64))

        # Reward *being* close (a per-step level), not *getting* closer. This is
        # the level that accumulates over time and enables the hovering exploit.
        proximity_bonus = self.scale_factor * max(0.0, 1.0 - distance)

        terminal_reward = 0.0
        if terminated:
            terminal_reward = (
                self.success_reward if float(reward) >= 0.0 else -self.crash_penalty
            )

        return obs, proximity_bonus + terminal_reward, terminated, truncated, info
