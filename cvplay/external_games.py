"""Explicitly authorized, whitelisted, offline third-party environment adapters.

Gymnasium implements the game mechanics. Learners receive only rendered RGB
frames, a bounded key allowlist, and native step outcomes.
"""
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import math
from PIL import Image

from .actions import ActionCapabilities
from .core import Observation, Outcome

PROVIDER_VERSION = "1.2.1"
RENDER_SIZE = (160,160)
HORIZON = 64


def provider_scope():
    try:
        packages = {name:version(name) for name in ("gymnasium","pygame","Pillow","numpy")}
    except PackageNotFoundError as exc:
        raise RuntimeError('Install the optional external environments: pip install -e ".[external]"') from exc
    if packages["gymnasium"] != PROVIDER_VERSION:
        raise ValueError("Unsupported Gymnasium version; install the pinned external extra")
    return packages


class GymGame:
    """Trusted installed library only; no plugin imports or arbitrary environment IDs."""
    gym_id = None
    kwargs = {}
    allowed_keys = ()

    def __init__(self):
        provider_scope()
        import gymnasium as gym
        self._env = gym.make(self.gym_id,render_mode="rgb_array",
                             max_episode_steps=HORIZON,**self.kwargs)
        self._closed = False
        self._done = True
        try:
            if (not isinstance(self._env.action_space,gym.spaces.Discrete) or
                    self._env.action_space.n != len(self.allowed_keys) or self._env.action_space.start != 0):
                raise ValueError("External action space changed")
        except BaseException:
            self.close()
            raise

    def reset(self,seed):
        if self._closed:
            raise RuntimeError("External game is closed")
        if type(seed) is not int or not 0 <= seed <= 10**9:
            raise ValueError("Invalid external seed")
        # Deliberately discard the numerical observation and info.
        self._env.reset(seed=seed)
        self._done = False
        self._steps = 0

    def observe(self):
        if self._closed:
            raise RuntimeError("External game is closed")
        import numpy as np
        rgb = self._env.render()
        if (not isinstance(rgb,np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or
                rgb.shape[2] != 3 or not 1 <= rgb.shape[0] <= 2048 or
                not 1 <= rgb.shape[1] <= 2048):
            raise ValueError("External game did not return bounded RGB pixels")
        frame = Image.fromarray(rgb)
        frame.thumbnail(RENDER_SIZE,Image.Resampling.NEAREST)
        return Observation.from_image(frame)

    def act(self,action):
        self.action_capabilities.authorize(action)
        if self._closed or self._done:
            raise RuntimeError("External game is not active")
        _,reward,terminated,truncated,_ = self._env.step(self.allowed_keys.index(action.key))
        self._steps += 1
        self._done = bool(terminated or truncated)
        if not math.isfinite(float(reward)):
            raise ValueError("External game returned a nonfinite reward")
        if truncated and not terminated and self._steps < HORIZON:
            raise RuntimeError("External game truncated before the configured horizon")
        # A time limit is not a native terminal success and must not qualify
        # an incomplete trajectory. The external runner is capped at HORIZON.
        return Outcome(float(reward),bool(terminated))

    def close(self):
        if not self._closed:
            self._closed = True
            self._env.close()

    @classmethod
    def scope(cls):
        return dict(provider="gymnasium",packages=provider_scope(),game_id=cls.gym_id,
                    options=cls.kwargs,render_size=list(RENDER_SIZE),horizon=HORIZON,
                    action_mapping=list(cls.allowed_keys),adapter_version=1)


class FrozenLake(GymGame):
    gym_id = "FrozenLake-v1"
    kwargs = {"map_name":"4x4","is_slippery":False}
    allowed_keys = ("a","b","c","d")
    action_capabilities = ActionCapabilities(allowed_keys)


class Taxi(GymGame):
    gym_id = "Taxi-v3"
    allowed_keys = ("a","b","c","d","e","f")
    action_capabilities = ActionCapabilities(allowed_keys)


class MountainCar(GymGame):
    gym_id = "MountainCar-v0"
    allowed_keys = ("a","b","c")
    action_capabilities = ActionCapabilities(allowed_keys)


EXTERNAL_GAMES = {
    "external-frozen-lake": (FrozenLake,"Achieve the visible objective"),
    "external-taxi": (Taxi,"Achieve the visible objective"),
    "external-mountain-car": (MountainCar,"Achieve the visible objective"),
}


def train_external(profile,game,*,episodes=100,max_steps=40,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit offline external-game authorization required")
    from .credit import train_credit
    result = train_credit(profile,game,episodes=episodes,max_steps=max_steps,external=True)
    return dict(result,provider=EXTERNAL_GAMES[game][0].scope())


def evaluate_external(profile,game,*,split="holdout",max_steps=40,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit offline external-game authorization required")
    from .credit import evaluate_credit
    result = evaluate_credit(profile,game,split=split,max_steps=max_steps,external=True)
    for name in ("baseline","candidate"):
        rows = result["results"][name]
        known = all(row["reward"] is not None and not row["unknown_rewards"] for row in rows)
        result[name]["mean_return_within_budget"] = sum(row["reward"] for row in rows)/len(rows) if known else None
        result[name]["positive_terminal_rate"] = sum(bool(row["terminal"] and row["reward"] is not None and
                                                           row["reward"] > 0 and not row["unknown_rewards"])
                                                       for row in rows)/len(rows) if known else None
    result["provider"] = EXTERNAL_GAMES[game][0].scope()
    result["promotion"] = False
    return result
