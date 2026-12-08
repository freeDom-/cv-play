"""Independent visual relay benchmark with reserved layout and mechanic shifts.

Public fixtures are reproducible, not secret tests. The training entry point
never instantiates a holdout episode; evaluation runs in disposable profiles.
"""
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
import random
import json
import sqlite3

from PIL import Image, ImageDraw

from .actions import ActionCapabilities
from .algorithms import create_algorithm
from .benchmarks import RandomBaseline
from .core import Observation, Outcome, Skill
from .engine import run_episode, train_iteration
from .storage import Profile, canonical

SUITE = "visual-relay-v2"
SCOPE = "benchmark-v2-relay"
SEEDS = MappingProxyType({
    "train": tuple(range(1100, 1108)),
    "development": tuple(range(2100, 2108)),
    "holdout": tuple(range(3100, 3108)),
})
GOAL = "Complete the visible objective"
MAX_STEPS = 12


class VisualRelay:
    allowed_keys = ()
    action_capabilities = ActionCapabilities((), ("click",), ("left",))

    def reset(self, seed):
        if type(seed) is not int:
            raise ValueError("Invalid relay seed")
        split = next((name for name, seeds in SEEDS.items() if seed in seeds), None)
        if split is None:
            raise ValueError("Seed is outside the reserved benchmark")
        self.rng = random.Random(seed)
        self.split = split
        self.stage = 0
        self.steps = 0
        self.done = False
        self.required = 2 if split == "holdout" else 1
        self._place()

    def _place(self):
        # Nonoverlapping horizontal ranges across the three splits.
        left, right = {"train": (12, 72), "development": (120, 180),
                       "holdout": (228, 276)}[self.split]
        self.x = self.rng.randint(left, right) if not self.stage else self.rng.randint(12, 72)
        self.y = self.rng.randint(32, 180)

    def observe(self):
        image = Image.new("RGB", (320, 240), (24, 48, 80))
        draw = ImageDraw.Draw(image)
        if not self.done:
            draw.rectangle((self.x,self.y,self.x+32,self.y+32), fill=(240,216,32))
            if self.split != "train":
                draw.rectangle((130, 12, 166, 25), fill=(40,180,160))
            if self.split == "holdout":
                draw.rectangle((180, 12, 216, 25), fill=(180,64,96))
            for i in range(self.required):
                draw.rectangle((12+i*16, 8, 21+i*16, 17),
                               fill=(32,224,64) if i < self.stage else (112,112,112))
        return Observation.from_image(image)

    def act(self, action):
        self.action_capabilities.authorize(action)
        if self.done:
            raise RuntimeError("Episode already terminal")
        self.steps += 1
        x,y = action.point
        hit = self.x <= x*319 <= self.x+32 and self.y <= y*239 <= self.y+32
        if hit:
            self.stage += 1
            if self.stage == self.required:
                self.done = True
                return Outcome(1, True)
            self._place()
        if self.steps >= MAX_STEPS:
            self.done = True
            return Outcome(-1, True)
        return Outcome(0,False)

    def close(self):
        pass


def _limits(max_steps):
    if type(max_steps) is not int or not 1 <= max_steps <= MAX_STEPS:
        raise ValueError("Invalid benchmark v2 step budget")


def _digest(skills):
    return sha256(canonical([s.to_dict() for s in skills]).encode()).hexdigest()


def train_v2(root, *, max_steps=MAX_STEPS):
    _limits(max_steps)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    profile = Profile(root)
    profile.bind_environment(SCOPE)
    report = train_iteration(VisualRelay, profile, create_algorithm("relative-v1"), GOAL,
                             episodes=len(SEEDS["train"]), seed=SEEDS["train"][0],
                             evaluation_seeds=SEEDS["development"], max_steps=max_steps)
    version, skills = profile.champion()
    manifest = dict(suite=SUITE, schema_version=2, algorithm="relative-v1",
                    training_seeds=list(SEEDS["train"]), development_seeds=list(SEEDS["development"]),
                    champion_version=version, policy_sha256=_digest(skills), max_steps=max_steps,
                    capabilities=VisualRelay.action_capabilities.describe())
    profile.set_setting("benchmark_v2_manifest", manifest)
    return dict(report, manifest=manifest, holdout_evaluated=False)


def evaluate_frozen_v2(skills, *, split="holdout", max_steps=MAX_STEPS):
    _limits(max_steps)
    if split not in ("development","holdout"):
        raise ValueError("Invalid evaluation split")
    if not isinstance(skills,(list,tuple)) or len(skills)>100:
        raise ValueError("Invalid benchmark skill catalog")
    caps = VisualRelay.action_capabilities
    frozen = [Skill.parse(s.to_dict()) for s in skills]
    for skill in frozen:
        caps.authorize(skill.action)
    results = {name: [] for name in ("empty","candidate","random")}
    with TemporaryDirectory(prefix="cv-play-benchmark-v2-") as root:
        scratch = Profile(Path(root))
        for index,seed in enumerate(SEEDS[split]):
            names = tuple(results)
            shift = index % len(names)
            for name in names[shift:]+names[:shift]:
                env = VisualRelay()
                try:
                    env.reset(seed)
                except BaseException:
                    env.close()
                    raise
                result = run_episode(env,scratch,RandomBaseline(seed) if name=="random" else None,
                                     GOAL,skills=frozen if name=="candidate" else [],
                                     max_steps=max_steps,mode="benchmark-v2",expected_capabilities=caps)
                row = asdict(result)
                del row["session"]
                results[name].append(dict(row,seed=seed))
            if len({rows[-1]["initial_frame"] for rows in results.values()})!=1:
                raise RuntimeError("Benchmark v2 paired initial frames differ")
    def summarize(rows):
        n = len(rows)
        known = all(row["unknown_rewards"]==0 for row in rows)
        return dict(episodes=n, success_rate=sum(row["terminal"] and row["reward"] is not None
                    and row["reward"]>0 and not row["unknown_rewards"] for row in rows)/n,
                    terminal_rate=sum(row["terminal"] for row in rows)/n,
                    mean_steps=sum(row["steps"] for row in rows)/n,
                    mean_reward=sum(row["reward"] or 0 for row in rows)/n if known else None,
                    native_reward_episodes=sum(row["reward"] is not None for row in rows),
                    http_requests=sum(row["http_requests"] for row in rows))
    summary = {name:summarize(rows) for name,rows in results.items()}
    def delta(a,b):
        return (b["reward"] or 0)-(a["reward"] or 0) if not a["unknown_rewards"] and not b["unknown_rewards"] else None
    paired = [dict(seed=a["seed"],reward_delta=delta(a,b),step_delta=b["steps"]-a["steps"],
                   random_reward_delta=delta(r,b),random_step_delta=b["steps"]-r["steps"])
              for a,b,r in zip(results["empty"],results["candidate"],results["random"])]
    return dict(schema_version=2,suite=SUITE,split=split,seeds=list(SEEDS[split]),max_steps=max_steps,
                policy_sha256=_digest(frozen),mechanic="two-stage-relay" if split=="holdout" else "single-target",
                summary=summary,paired=paired,results=results,promotion=False,
                recordings_retained=False,public_holdout=True)


def evaluate_v2(root, *, split="holdout", max_steps=MAX_STEPS):
    _limits(max_steps)
    if split not in ("development","holdout"):
        raise ValueError("Invalid evaluation split")
    root = Path(root)
    path = root/"knowledge.sqlite3"
    if not path.is_file() or path.is_symlink() or root.is_symlink():
        raise ValueError("Benchmark v2 requires a completed training profile")
    # Read the environment, manifest and frozen champion from one consistent
    # SQLite snapshot; no initialization or schema migration on evaluation.
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=10)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        scope = db.execute("SELECT value FROM metadata WHERE key='environment'").fetchone()
        row = db.execute("SELECT value FROM metadata WHERE key='benchmark_v2_manifest' AND length(value)<=16384").fetchone()
        champion = db.execute("SELECT id,CASE WHEN length(skills)<=1048576 THEN skills END FROM versions ORDER BY id DESC LIMIT 1").fetchone()
        if scope != (SCOPE,) or row is None:
            raise ValueError("Benchmark v2 requires a completed training profile")
        manifest = json.loads(row[0])
        version = champion[0] if champion else None
        raw = json.loads(champion[1]) if champion and champion[1] is not None else []
        if champion and champion[1] is None or not isinstance(raw,list) or len(raw)>100:
            raise ValueError("Invalid frozen policy")
        skills = [Skill.parse(s) for s in raw]
    if not isinstance(manifest,dict) or manifest != dict(suite=SUITE,schema_version=2,algorithm="relative-v1",
            training_seeds=list(SEEDS["train"]),development_seeds=list(SEEDS["development"]),
            champion_version=version,policy_sha256=_digest(skills),max_steps=max_steps,
            capabilities=VisualRelay.action_capabilities.describe()):
        raise ValueError("Benchmark v2 manifest or frozen policy differs; use the original training step budget")
    return dict(evaluate_frozen_v2(skills,split=split,max_steps=max_steps),manifest=manifest)
