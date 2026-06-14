"""PPO training driver for the reward-variant experiments."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from ter.envs import make_env
from ter.utils import SafetyEvalCallback

__all__ = [
    "load_config",
    "resolve_device",
    "set_global_seeds",
    "build_vec_env",
    "train_from_config",
]


def build_vec_env(
    env_id: str,
    wrapper: str,
    wrapper_kwargs: dict[str, Any],
    seed: int,
    n_envs: int,
) -> VecEnv:
    """Build a (optionally parallel) vectorised, Monitor-wrapped training env.

    With ``n_envs == 1`` a single in-process environment is used (a
    :class:`DummyVecEnv`); with ``n_envs > 1`` the rollouts are collected in
    parallel across processes via :class:`SubprocVecEnv`, which is the main
    wall-clock speed-up on a multi-core CPU. Each sub-environment is seeded
    deterministically as ``seed + rank`` so runs remain reproducible.

    Args:
        env_id: The base Gymnasium environment id.
        wrapper: Name of the reward wrapper to apply.
        wrapper_kwargs: Keyword arguments forwarded to the wrapper.
        seed: Base seed; sub-environment ``i`` is seeded with ``seed + i``.
        n_envs: Number of parallel environments.

    Returns:
        A vectorised environment ready to be passed to PPO.
    """

    def _factory(rank: int):
        def _init() -> Monitor:
            env = make_env(
                env_id,
                wrapper=wrapper,
                wrapper_kwargs=wrapper_kwargs,
                seed=seed + rank,
            )

            return Monitor(env)

        return _init

    factories = [_factory(i) for i in range(n_envs)]
    vec_cls = DummyVecEnv if n_envs == 1 else SubprocVecEnv

    return vec_cls(factories)


def resolve_device(requested: str = "auto") -> str:
    """Resolve the compute device for PPO.

    Args:
        requested: ``"auto"`` to pick CUDA when available (falling back to CPU),
            or an explicit device string such as ``"cuda"`` or ``"cpu"``.

    Returns:
        The resolved device string passed to Stable-Baselines3.
    """
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    return requested


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load an experiment configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        The parsed configuration as a dictionary.
    """
    with Path(config_path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def set_global_seeds(seed: int) -> None:
    """Seed Python, NumPy and Stable-Baselines3 for reproducibility.

    Args:
        seed: The seed value to apply across all RNGs.
    """
    random.seed(seed)
    np.random.seed(seed)
    set_random_seed(seed)


def train_from_config(config: dict[str, Any]) -> tuple[PPO, Path]:
    """Train a PPO agent according to an experiment configuration.

    The configuration is expected to provide ``variant_name``, ``wrapper``,
    ``env_id``, ``wrapper_kwargs``, a ``ppo`` block of algorithm
    hyperparameters, ``total_timesteps``, ``n_eval_episodes``, ``seed``,
    ``tensorboard_log`` and ``model_path``.

    Args:
        config: The experiment configuration dictionary.

    Returns:
        A ``(model, model_path)`` tuple, where ``model_path`` is the location
        of the saved model (a ``.zip`` is appended by SB3).
    """
    seed = int(config["seed"])
    set_global_seeds(seed)

    env_id = config["env_id"]
    tensorboard_log = config["tensorboard_log"]
    Path(tensorboard_log).mkdir(parents=True, exist_ok=True)

    n_envs = int(config.get("n_envs", 1))
    env = build_vec_env(
        env_id,
        wrapper=config["wrapper"],
        wrapper_kwargs=config.get("wrapper_kwargs") or {},
        seed=seed,
        n_envs=n_envs,
    )

    ppo_kwargs = dict(config.get("ppo") or {})
    policy = ppo_kwargs.pop("policy", "MlpPolicy")
    device = resolve_device(config.get("device", "auto"))
    print(f"Using device: {device}")

    model = PPO(
        policy,
        env,
        seed=seed,
        tensorboard_log=tensorboard_log,
        device=device,
        verbose=1,
        **ppo_kwargs,
    )

    eval_freq = int(config.get("eval_freq", max(1, config["total_timesteps"] // 20)))
    history_path = Path(config["model_path"]).parent / "metrics_history.json"
    callback = SafetyEvalCallback(
        env_id=env_id,
        n_eval_episodes=int(config["n_eval_episodes"]),
        eval_freq=eval_freq,
        seed=seed,
        history_path=history_path,
        verbose=1,
    )

    model.learn(
        total_timesteps=int(config["total_timesteps"]),
        callback=callback,
        tb_log_name="PPO",
    )

    model_path = Path(config["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    env.close()

    return model, model_path
