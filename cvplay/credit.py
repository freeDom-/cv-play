"""Bounded, scope-pinned Monte Carlo learning from complete native trajectories."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
from itertools import product, islice
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import math
import random
import re

from .algorithms import create_algorithm
from .actions import ActionCapabilities, ExtendedAction, action_authorized, capabilities_for
from .core import Action, Decision
from .discovery import proposals
from .engine import run_episode
from .storage import Profile, canonical

MAX_EPISODES = 512
MAX_STEPS = 64
MAX_VALUES = MAX_EPISODES * MAX_STEPS
MAX_OPTIONS = 32
GAMMA = .95
DIGEST = re.compile(r"[a-f0-9]{64}")
SESSION = re.compile(r"[a-f0-9]{32}")


def action_pool(obs, caps):
    if not caps.extended:
        return tuple(Action(key) for key in caps.keys[:MAX_OPTIONS])
    # General multiscale spatial sampling, independent of game rules/layout.
    # Interleave these coarse grids with the existing visual proposals.
    candidates = []
    if "click" in caps.extended:
        for size in (3, 2):
            for x, y in product(((i+.5)/size for i in range(size)), repeat=2):
                for button in caps.buttons:
                    candidates.append(ExtendedAction.parse(dict(kind="click",point=[x,y],button=button)))
    source = iter(proposals(obs, caps))
    unique = {}
    for i in range(MAX_OPTIONS):
        items = list(islice(source, 1))
        if i < len(candidates):
            items.insert(0, candidates[i])
        for action in items:
            if action_authorized(caps, action):
                unique.setdefault(action.key, action)
            if len(unique) >= MAX_OPTIONS:
                return tuple(unique.values())
    return tuple(unique.values())


@dataclass(frozen=True)
class Trial:
    state: str
    action: str
    reward: float | None
    source: str
    terminal: bool

    def __post_init__(self):
        if not isinstance(self.state, str) or not DIGEST.fullmatch(self.state):
            raise ValueError("Invalid visual state")
        if not isinstance(self.action, str) or not 1 <= len(self.action) <= 1024:
            raise ValueError("Invalid action identity")
        if self.reward is not None and (type(self.reward) not in (int,float) or
                                       not -1e12 <= self.reward <= 1e12):
            raise ValueError("Invalid trajectory reward")
        if self.source not in ("native", "visual_proxy") or type(self.terminal) is not bool:
            raise ValueError("Invalid trajectory provenance")


def returns(trials):
    """First-visit discounted return; no synthetic reward written to evidence."""
    if not isinstance(trials, (list, tuple)) or not 1 <= len(trials) <= MAX_STEPS:
        raise ValueError("Invalid trajectory length")
    if any(not isinstance(t, Trial) for t in trials):
        raise ValueError("Invalid trajectory entry")
    if (not trials[-1].terminal or any(t.terminal for t in trials[:-1]) or
            any(t.source != "native" or t.reward is None for t in trials)):
        return None
    values = []
    future = 0.0
    for trial in reversed(trials):
        future = trial.reward + GAMMA * future
        values.append(future)
    seen = set()
    result = []
    for trial, value in zip(trials, reversed(values)):
        key = (trial.state, trial.action)
        if key not in seen:
            seen.add(key)
            result.append((key, value))
    return result


class CreditPolicy:
    """Visual-state/action values, seeded exploration and bounded revisits."""
    def __init__(self, values, seed, *, training=False):
        self.values = values
        self.rng = random.Random(seed)
        self.training = training
        self.visits = Counter()
        self.trials = []

    def state_key(self, obs):
        return obs.digest

    def decide(self, obs, allowed_keys, history, goal):
        return self.decide_action(obs, ActionCapabilities(tuple(allowed_keys)), history, goal)

    def decide_action(self, obs, caps, history, goal):
        pool = action_pool(obs, caps)
        if not pool:
            return Decision(None)
        state = self.state_key(obs)
        def score(action):
            key = (state, action.key)
            total, count = self.values.get(key, (0.0, 0))
            estimate = total / count if count else 0.0
            bonus = .25 / math.sqrt(count+1) if self.training else 0.0
            return estimate + bonus - .5*self.visits[key]
        if self.training and self.rng.random() < .25:
            # Prefer untried actions when exploring a repeated state.
            least = min(self.visits[state, action.key] for action in pool)
            action = self.rng.choice([a for a in pool if self.visits[state,a.key] == least])
        else:
            best = max(map(score, pool))
            action = self.rng.choice([a for a in pool if score(a) == best])
        self.visits[state, action.key] += 1
        return Decision(action, "Explore or replay estimated discounted native return")

    def observe_outcome(self, obs, action, outcome, reward_source):
        if not self.training or len(self.trials) >= MAX_STEPS:
            raise RuntimeError("Unexpected trajectory feedback")
        self.trials.append(Trial(self.state_key(obs), action.key, outcome.reward, reward_source, outcome.terminal))

    observe_action_outcome = observe_outcome


class CreditStore:
    """Atomic episode audit and cumulative values, separate from champion evidence."""
    def __init__(self, profile, game, caps, *, create=True, provider=None):
        self.profile = profile
        scope = dict(game=game, capabilities=caps.describe(), gamma=GAMMA, schema_version=1)
        if provider is not None:
            scope["provider"] = provider
        self.scope = canonical(scope)
        self.caps = caps
        profile.check_environment(game)
        if not create:
            with closing(profile.connect()) as db:
                exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='credit_scope'").fetchone()
                if not exists:
                    raise ValueError("No trained credit policy; run credit-train first")
                row = db.execute("""
                    SELECT 1 FROM credit_scope WHERE id=1 AND typeof(scope)='text'
                    AND length(scope)=? AND scope COLLATE BINARY=?
                """, (len(self.scope), self.scope)).fetchone()
                if row is None:
                    raise ValueError("Credit policy scope changed")
            return
        with closing(profile.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS credit_scope (id INTEGER PRIMARY KEY CHECK(id=1), scope TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS credit_episodes (
                    ordinal INTEGER PRIMARY KEY, session TEXT UNIQUE NOT NULL, seed INTEGER NOT NULL,
                    accepted INTEGER NOT NULL, trajectory TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS credit_values (
                    state TEXT NOT NULL, action TEXT NOT NULL, total REAL NOT NULL, visits INTEGER NOT NULL,
                    PRIMARY KEY(state,action));
            """)
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR IGNORE INTO credit_scope VALUES (1,?)", (self.scope,))
            if db.execute("SELECT scope FROM credit_scope WHERE id=1").fetchone()[0] != self.scope:
                raise ValueError("Credit policy scope changed")

    def snapshot(self):
        with closing(self.profile.connect()) as db:
            db.execute("BEGIN")
            revision = db.execute("SELECT COUNT(*) FROM credit_episodes").fetchone()[0]
            rows = db.execute("SELECT state,action,total,visits FROM credit_values LIMIT ?", (MAX_VALUES+1,)).fetchall()
            if revision > MAX_EPISODES or len(rows) > MAX_VALUES:
                raise ValueError("Credit storage budget exceeded")
            values = {}
            for state,action,total,count in rows:
                if (not isinstance(state,str) or not DIGEST.fullmatch(state) or
                        type(count) is not int or not 1 <= count <= MAX_EPISODES or
                        type(total) not in (int,float) or not math.isfinite(total)):
                    raise ValueError("Invalid stored credit estimate")
                self._authorize(action)
                values[state,action] = (total,count)
            return revision, values

    def _authorize(self, key):
        if not isinstance(key,str) or len(key) > 1024:
            raise ValueError("Invalid credit action")
        action = ExtendedAction.parse(json.loads(key[10:])) if key.startswith("action-v2:") else Action(key)
        self.caps.authorize(action)
        if action.key != key:
            raise ValueError("Noncanonical credit action")

    def commit(self, revision, seed, result, trials):
        if type(revision) is not int or not 0 <= revision < MAX_EPISODES:
            raise ValueError("Credit episode budget exhausted")
        if type(seed) is not int or not 0 <= seed <= 10**9:
            raise ValueError("Invalid credit seed")
        if not isinstance(result.session,str) or not SESSION.fullmatch(result.session):
            raise ValueError("Invalid credit session")
        if len(trials) != result.steps or len(trials) > MAX_STEPS:
            raise ValueError("Incomplete trajectory feedback")
        for trial in trials:
            if not isinstance(trial, Trial):
                raise ValueError("Invalid trajectory entry")
            self._authorize(trial.action)
        estimates = returns(trials) if trials else None
        accepted = estimates is not None and result.terminal and not result.unknown_rewards
        with closing(self.profile.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT COUNT(*) FROM credit_episodes").fetchone()[0] != revision:
                raise RuntimeError("Credit policy changed; retry from latest snapshot")
            evidence = db.execute("""SELECT step,before_hash,key,reward,reward_source
                FROM evidence WHERE session=? ORDER BY step LIMIT ?""",
                (result.session,MAX_STEPS+1)).fetchall()
            expected = [(i,t.state,t.action,t.reward,t.source) for i,t in enumerate(trials)]
            if evidence != expected:
                raise ValueError("Trajectory feedback disagrees with recorded evidence")
            db.execute("INSERT INTO credit_episodes VALUES (?,?,?,?,?)",
                       (revision+1,result.session,seed,int(accepted),canonical([asdict(t) for t in trials])))
            if accepted:
                for (state,action),value in estimates:
                    db.execute("""INSERT INTO credit_values VALUES (?,?,?,1)
                        ON CONFLICT(state,action) DO UPDATE SET total=total+excluded.total,visits=visits+1""",
                        (state,action,value))
        return accepted


def _episode(factory, profile, policy, seed, goal, caps, steps, training):
    env = factory()
    try:
        env.reset(seed)
    except BaseException:
        env.close()
        raise
    return run_episode(env, profile, policy, goal, max_steps=steps,
                       learn=training, mode="train" if training else "credit-evaluate",
                       expected_capabilities=caps, refresh_unchanged=training)


def _settings(game, steps, external=False, authorize_external=False):
    from .benchmarks import BENCHMARKS
    if type(external) is not bool or type(authorize_external) is not bool or external != authorize_external:
        raise ValueError("Explicit offline external-game authorization required")
    if external:
        from .external_games import EXTERNAL_GAMES
        registry = EXTERNAL_GAMES
    else:
        registry = BENCHMARKS
    if game not in registry or type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        raise ValueError("Invalid credit game or step budget")
    factory,goal = registry[game]
    return factory,goal,capabilities_for(factory),factory.scope() if external else None


def train_credit(profile, game, *, episodes=16, max_steps=40, external=False, authorize_external=False):
    from .benchmark_games import SPLIT_SEEDS
    if type(episodes) is not int or not 1 <= episodes <= 100:
        raise ValueError("Invalid credit episode count")
    factory,goal,caps,provider = _settings(game,max_steps,external,authorize_external)
    profile.bind_environment(game)
    store = CreditStore(profile,game,caps,provider=provider)
    revision, values = store.snapshot()
    if revision + episodes > MAX_EPISODES:
        raise ValueError("Credit episode budget exhausted")
    rows = []
    seeds = SPLIT_SEEDS["train"]
    for _ in range(episodes):
        seed = seeds[revision % len(seeds)]
        policy = create_algorithm("credit-v1", values=values, seed=revision+1000, training=True)
        result = _episode(factory,profile,policy,seed,goal,caps,max_steps,True)
        accepted = store.commit(revision,seed,result,policy.trials)
        rows.append(dict(session=result.session,seed=seed,steps=result.steps,reward=result.reward,
                         terminal=result.terminal,accepted=bool(accepted)))
        if accepted:
            for key, value in returns(policy.trials):
                total, count = values.get(key, (0.0,0))
                values[key] = (total+value,count+1)
        revision += 1
    return dict(game=game,episodes=rows,revision=revision,state_actions=len(values),
                accepted=sum(row["accepted"] for row in rows),promotion=False)


def evaluate_credit(profile, game, *, split="holdout", max_steps=40, external=False, authorize_external=False, checkpoint=None):
    from .benchmark_games import SPLIT_SEEDS
    if split not in ("development","holdout"):
        raise ValueError("Invalid credit evaluation split")
    factory,goal,caps,provider = _settings(game,max_steps,external,authorize_external)
    if checkpoint is None:
        revision,values = CreditStore(profile,game,caps,create=False,provider=provider).snapshot()
    else:
        if external:
            raise ValueError("Checkpoints v1 support built-in credit environments only")
        from .checkpoints import CheckpointStore
        store = CheckpointStore(profile,game)
        if checkpoint == "selected":
            checkpoint,revision,values = store.load_selected()
        else:
            revision,values = store.load(checkpoint)
    arms = {"baseline":{}, "candidate":values}
    rows = {name:[] for name in arms}
    with TemporaryDirectory(prefix="cv-play-credit-") as root:
        scratch = Profile(Path(root))
        for index,seed in enumerate(SPLIT_SEEDS[split]):
            order = tuple(arms) if index%2==0 else tuple(reversed(arms))
            for name in order:
                policy = create_algorithm("credit-v1", values=arms[name], seed=seed)
                result = _episode(factory,scratch,policy,seed,goal,caps,max_steps,False)
                row = asdict(result)
                del row["session"]
                row["seed"] = seed
                rows[name].append(row)
            if rows["baseline"][-1]["initial_frame"] != rows["candidate"][-1]["initial_frame"]:
                raise RuntimeError("Paired credit initial frames differ")
    def summary(items):
        complete = all(r["terminal"] and r["reward"] is not None and not r["unknown_rewards"] for r in items)
        return dict(mean_reward=sum(r["reward"] for r in items)/len(items) if complete else None,
                    terminal_rate=sum(r["terminal"] for r in items)/len(items),
                    mean_steps=sum(r["steps"] for r in items)/len(items),
                    http_requests=sum(r["http_requests"] for r in items))
    baseline,candidate = (summary(rows[name]) for name in arms)
    improved = (baseline["mean_reward"] is not None and candidate["mean_reward"] is not None and
                candidate["mean_reward"] > baseline["mean_reward"])
    return dict(game=game,revision=revision,split=split,results=rows,baseline=baseline,
                candidate=candidate,improved=improved,promotion=False,
                **({"checkpoint":checkpoint} if checkpoint is not None else {}))
