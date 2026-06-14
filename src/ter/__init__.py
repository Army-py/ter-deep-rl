"""TER: Reward design and its influence on Deep RL policy quality and safety.

This package provides reward-modifying Gymnasium wrappers for ``LunarLander``,
together with PPO training, evaluation, and TensorBoard logging utilities used
to compare how different reward formulations affect the learned policy.
"""

import warnings

# pygame (pulled in by gymnasium's Box2D rendering) imports the deprecated
# ``pkg_resources`` API on import, emitting a UserWarning we cannot fix
# upstream. Filtered here, before pygame is first imported, to keep run logs
# focused on training output.
warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API.*",
    category=UserWarning,
    module="pygame.pkgdata",
)

__version__ = "0.1.0"
