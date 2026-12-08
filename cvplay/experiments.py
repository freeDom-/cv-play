"""Durable, bounded experiments against explicitly resettable environments."""
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import re
import sqlite3
import uuid

from .analysis import analyze_session
from .core import Skill
from .actions import capabilities_for, action_authorized
from .engine import EVALUATION_SEEDS, run_episode
from .storage import canonical


@dataclass(frozen=True)
class Experiment:
    environment: str
    hypothesis: str
    skill: Skill
    expected: str
    seed: int
    trials: int

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, dict) or set(raw) != {"environment", "hypothesis", "skill", "expected", "seed", "trials"}:
            raise ValueError("Invalid experiment fields")
        if not isinstance(raw["environment"], str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", raw["environment"]):
            raise ValueError("Invalid environment identifier")
        if not isinstance(raw["hypothesis"], str) or not 1 <= len(raw["hypothesis"].strip()) <= 1000:
            raise ValueError("Invalid hypothesis")
        if raw["expected"] not in ("positive_reward", "nonpositive_reward", "screen_changed", "screen_unchanged"):
            raise ValueError("Invalid prediction")
        if type(raw["seed"]) is not int or not 0 <= raw["seed"] <= 10**9 or type(raw["trials"]) is not int or not 1 <= raw["trials"] <= 100:
            raise ValueError("Invalid seed or trial count")
        if set(range(raw["seed"], raw["seed"] + raw["trials"])).intersection(EVALUATION_SEEDS):
            raise ValueError("Experiment seeds overlap promotion benchmark")
        return cls(raw["environment"], raw["hypothesis"], Skill.parse(raw["skill"]), raw["expected"], raw["seed"], raw["trials"])

    def describe(self):
        return dict(environment=self.environment, hypothesis=self.hypothesis, skill=self.skill.to_dict(),
                    expected=self.expected, seed=self.seed, trials=self.trials)


class ExperimentStore:
    """One reset/one action per trial; interrupted claims require explicit recovery."""
    def __init__(self, profile):
        self.profile = profile
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY, spec TEXT NOT NULL, state TEXT NOT NULL,
                    token TEXT, error TEXT);
                CREATE TABLE IF NOT EXISTS trials (
                    experiment TEXT NOT NULL REFERENCES experiments(id), number INTEGER NOT NULL,
                    result TEXT NOT NULL, PRIMARY KEY(experiment, number));
            """)

    def connect(self):
        db = sqlite3.connect(self.profile.root / "experiments.sqlite3", timeout=10)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def enqueue(self, spec):
        spec = Experiment.parse(spec.describe())
        self.profile.check_environment(spec.environment)
        if set(range(spec.seed, spec.seed+spec.trials)).intersection(self.profile.evaluation_seeds(EVALUATION_SEEDS)):
            raise ValueError("Experiment seeds overlap profile evaluation benchmark")
        self.profile.bind_environment(spec.environment)
        raw = canonical(spec.describe())
        ident = hashlib.sha256(raw.encode()).hexdigest()
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?, 'queued',NULL,NULL)", (ident, raw))
        return ident

    def propose(self, environment, seed=20001, trials=6, *, capabilities=None):
        # Validate before assigning an environment or enqueuing any proposal.
        candidates = self.profile.candidates()
        if capabilities is not None:
            candidates = [s for s in candidates if action_authorized(capabilities, s.action)]
        proposals = [Experiment.parse(Experiment(environment, "Candidate skill produces positive native reward",
                                       skill, "positive_reward", seed, trials).describe()) for skill in candidates]
        self.profile.check_environment(environment)
        return [self.enqueue(spec) for spec in proposals]

    def list(self):
        with closing(self.connect()) as db:
            ids = [row[0] for row in db.execute("SELECT id FROM experiments ORDER BY rowid")]
        return [self.get(ident) for ident in ids]

    def get(self, ident):
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            row = db.execute("SELECT spec,state,error FROM experiments WHERE id=?", (ident,)).fetchone()
            if row is None:
                raise ValueError("Unknown experiment")
            results = [json.loads(r[0]) for r in db.execute("SELECT result FROM trials WHERE experiment=? ORDER BY number", (ident,))]
        counts = {v: sum(r["verdict"] == v for r in results) for v in ("supported", "contradicted", "inconclusive")}
        return dict(id=ident, spec=json.loads(row[0]), state=row[1], error=row[2], results=results, counts=counts)

    def recover(self, ident):
        """Caller must confirm that the previous worker has stopped."""
        with closing(self.connect()) as db, db:
            if db.execute("UPDATE experiments SET state='paused',token=NULL,error='interrupted' WHERE id=? AND state='running'", (ident,)).rowcount != 1:
                raise ValueError("Experiment is not running")

    def run_one(self, ident, environment, factory):
        token = uuid.uuid4().hex
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT spec,state FROM experiments WHERE id=?", (ident,)).fetchone()
            if row is None:
                raise ValueError("Unknown experiment")
            spec = Experiment.parse(json.loads(row[0]))
            if spec.environment != environment:
                raise ValueError("Experiment environment mismatch")
            self.profile.check_environment(environment)
            if set(range(spec.seed, spec.seed+spec.trials)).intersection(self.profile.evaluation_seeds(EVALUATION_SEEDS)):
                raise ValueError("Experiment seeds overlap profile evaluation benchmark")
            if row[1] == "complete":
                return False
            if row[1] == "running":
                raise RuntimeError("Experiment already claimed; recover only after worker stops")
            number = db.execute("SELECT COUNT(*) FROM trials WHERE experiment=?", (ident,)).fetchone()[0]
            self.profile.bind_environment(environment)
            db.execute("UPDATE experiments SET state='running',token=?,error=NULL WHERE id=?", (token, ident))
        try:
            env = factory()
            try:
                env.reset(spec.seed + number)
                if not action_authorized(capabilities_for(env), spec.skill.action):
                    raise ValueError("Experiment key or action not authorized")
            except BaseException:
                env.close()
                raise
            episode = run_episode(env, self.profile, None, spec.hypothesis, skills=[spec.skill], max_steps=1, mode="experiment")
            report = analyze_session(self.profile.root, episode.session)
            observed = None
            if episode.steps == 1 and report["complete_recording"]:
                if spec.expected.endswith("_reward") and episode.reward is not None:
                    observed = "positive_reward" if episode.reward > 0 else "nonpositive_reward"
                elif spec.expected.startswith("screen_"):
                    observed = "screen_unchanged" if report["unchanged_keys"] else "screen_changed"
            verdict = "inconclusive" if observed is None else "supported" if observed == spec.expected else "contradicted"
            result = dict(number=number, seed=spec.seed + number, session=episode.session, steps=episode.steps,
                          reward=episode.reward, observed=observed, verdict=verdict)
            with closing(self.connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                state = "complete" if number + 1 == spec.trials else "queued"
                if db.execute("UPDATE experiments SET state=?,token=NULL WHERE id=? AND token=? AND state='running'", (state, ident, token)).rowcount != 1:
                    raise RuntimeError("Experiment claim lost; result not committed")
                db.execute("INSERT INTO trials VALUES (?,?,?)", (ident, number, canonical(result)))
            return True
        except BaseException as exc:
            with closing(self.connect()) as db, db:
                db.execute("UPDATE experiments SET state='paused',token=NULL,error=? WHERE id=? AND token=?", (type(exc).__name__, ident, token))
            raise
