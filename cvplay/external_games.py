"""Explicitly authorized, whitelisted, offline third-party environment adapters.

Gymnasium implements the game mechanics. Learners receive only rendered RGB
frames, a bounded key allowlist, and native step outcomes.
"""
from importlib.metadata import version, PackageNotFoundError
from contextlib import closing
import json
import math
import os
import platform
import re
import time
import uuid
from PIL import Image

from .actions import ActionCapabilities
from .core import Observation, Outcome
from .storage import canonical

PROVIDER_VERSION = "1.2.1"
RENDER_SIZE = (160,160)
HORIZON = 64


def provider_scope():
    try:
        packages = {name:version(name) for name in ("gymnasium","pygame","Pillow","numpy")}
    except PackageNotFoundError as exc:
        raise RuntimeError('Install the optional external environments: pip install -e ".[external]"') from exc
    if packages["gymnasium"] != PROVIDER_VERSION or packages["pygame"] != "2.6.1":
        raise ValueError("Unsupported Gymnasium/pygame version; install the pinned external extra")
    try:
        version("pygame-ce")
    except PackageNotFoundError:
        pass
    else:
        raise ValueError("Use a clean virtual environment without conflicting pygame-ce")
    return packages


class GymGame:
    """Trusted installed library only; no plugin imports or arbitrary environment IDs."""
    gym_id = None
    kwargs = {}
    allowed_keys = ()

    def __init__(self):
        provider_scope()
        self._env = None
        self._closed = False
        self._done = True

    def reset(self,seed):
        if self._closed:
            raise RuntimeError("External game is closed")
        if type(seed) is not int or not 0 <= seed <= 10**9:
            raise ValueError("Invalid external seed")
        # Recreate renderer state as well as logical state. Never reuse
        # orientation, animation or display caches from the previous trial.
        self._done = True
        if self._env is not None:
            old,self._env = self._env,None
            old.close()
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT","1")
        import gymnasium as gym
        env = gym.make(self.gym_id,render_mode="rgb_array",
                       max_episode_steps=HORIZON,**self.kwargs)
        try:
            if (not isinstance(env.action_space,gym.spaces.Discrete) or
                    env.action_space.n != len(self.allowed_keys) or env.action_space.start != 0):
                raise ValueError("External action space changed")
            # Deliberately discard the numerical observation and info.
            env.reset(seed=seed)
        except BaseException:
            env.close()
            raise
        self._env = env
        self._done = False
        self._steps = 0

    def observe(self):
        if self._closed or self._env is None:
            raise RuntimeError("External game is not initialized or is closed")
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
            if self._env is not None:
                env,self._env = self._env,None
                env.close()

    @classmethod
    def scope(cls):
        return dict(provider="gymnasium",packages=provider_scope(),game_id=cls.gym_id,
                    options=dict(cls.kwargs),render_size=list(RENDER_SIZE),horizon=HORIZON,
                    platform=platform.system(),machine=platform.machine(),python=platform.python_version(),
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
    result = train_credit(profile,game,episodes=episodes,max_steps=max_steps,external=True,authorize_external=True)
    return dict(result,provider=EXTERNAL_GAMES[game][0].scope())


def evaluate_external(profile,game,*,split="holdout",max_steps=40,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit offline external-game authorization required")
    from .credit import evaluate_credit
    result = evaluate_credit(profile,game,split=split,max_steps=max_steps,external=True,authorize_external=True)
    for name in ("baseline","candidate"):
        rows = result["results"][name]
        known = all(row["reward"] is not None and not row["unknown_rewards"] for row in rows)
        result[name]["mean_return_within_budget"] = sum(row["reward"] for row in rows)/len(rows) if known else None
        result[name]["positive_terminal_rate"] = sum(bool(row["terminal"] and row["reward"] is not None and
                                                           row["reward"] > 0 and not row["unknown_rewards"])
                                                       for row in rows)/len(rows) if known else None
    result["provider"] = EXTERNAL_GAMES[game][0].scope()
    result["promotion"] = False
    result["recordings_retained"] = False
    result["id"] = uuid.uuid4().hex
    with closing(profile.connect()) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS external_evaluations (
            id TEXT PRIMARY KEY, created REAL NOT NULL, report TEXT NOT NULL)""")
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT COUNT(*) FROM external_evaluations").fetchone()[0] >= 100:
            raise ValueError("External evaluation report budget exhausted")
        db.execute("INSERT INTO external_evaluations VALUES (?,?,?)",
                   (result["id"],time.time(),canonical(result)))
    return result


def external_report(profile,ident):
    if not isinstance(ident,str) or not re.fullmatch(r"[a-f0-9]{32}",ident):
        raise ValueError("Invalid external evaluation ID")
    with closing(profile.connect()) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='external_evaluations'").fetchone():
            raise ValueError("No external evaluations")
        row = db.execute("SELECT report FROM external_evaluations WHERE id=?",(ident,)).fetchone()
    if row is None:
        raise ValueError("Unknown external evaluation")
    return json.loads(row[0])
