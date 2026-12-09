"""Durable, synchronous reference training jobs with iteration checkpoints."""
from contextlib import closing
from dataclasses import dataclass
import json
import re
import sqlite3
import time
import uuid

from .actions import capabilities_for
from .engine import EVALUATION_SEEDS, train_iteration
from .exploration_memory import PersistentExplorer
from .storage import canonical


@dataclass(frozen=True)
class TrainingSpec:
    environment: str
    goal: str
    explorer: str
    iterations: int
    episodes: int
    max_steps: int
    allow_efficient_ties: bool = False
    autonomous: bool = False

    def __post_init__(self):
        if not isinstance(self.environment, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", self.environment):
            raise ValueError("Invalid training environment")
        if not isinstance(self.goal, str) or not self.goal.strip() or len(self.goal) > 1000:
            raise ValueError("Invalid training goal")
        if self.explorer not in ("adaptive", "relative"):
            raise ValueError("Expected adaptive or relative explorer")
        for value, maximum in ((self.iterations, 100), (self.episodes, 100), (self.max_steps, 1000)):
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError("Invalid training job limits")
        if type(self.allow_efficient_ties) is not bool:
            raise ValueError("Invalid efficiency option")
        if type(self.autonomous) is not bool:
            raise ValueError("Invalid autonomous option")
        if self.autonomous and (self.iterations > 20 or self.episodes > 16 or self.max_steps > 64):
            raise ValueError("Autonomous jobs allow at most 20 iterations, 16 episodes and 64 steps")

    def describe(self):
        return dict(environment=self.environment, goal=self.goal, explorer=self.explorer,
                    iterations=self.iterations, episodes=self.episodes, max_steps=self.max_steps,
                    allow_efficient_ties=self.allow_efficient_ties, autonomous=self.autonomous)

    @classmethod
    def parse(cls, raw):
        fields = {"environment", "goal", "explorer", "iterations", "episodes", "max_steps", "allow_efficient_ties"}
        if not isinstance(raw, dict) or set(raw) not in (fields, fields | {"autonomous"}):
            raise ValueError("Invalid training specification")
        return cls(**raw)


class TrainingJobs:
    """One claimed iteration at a time per profile; no background worker."""
    def __init__(self, profile, *, read_only=False):
        self.profile = profile
        self.read_only = read_only
        if read_only:
            return
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, created REAL NOT NULL, spec TEXT NOT NULL,
                    scope TEXT NOT NULL, seeds TEXT NOT NULL, state TEXT NOT NULL,
                    token TEXT, request TEXT, error TEXT);
                CREATE UNIQUE INDEX IF NOT EXISTS one_running_training_job
                    ON jobs(state) WHERE state='running';
                CREATE TABLE IF NOT EXISTS iterations (
                    job TEXT NOT NULL REFERENCES jobs(id), number INTEGER NOT NULL,
                    result TEXT NOT NULL, PRIMARY KEY(job,number));
            """)

    def connect(self):
        path = self.profile.root / "training.sqlite3"
        if self.read_only:
            if path.is_symlink() or not path.is_file():
                raise ValueError("Missing training database")
            db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True, timeout=10)
            db.execute("PRAGMA query_only=ON")
        else:
            db = sqlite3.connect(path, timeout=10)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def create(self, spec, factory):
        spec = TrainingSpec.parse(spec.describe())
        caps = capabilities_for(factory)
        self.profile.check_environment(spec.environment)
        seeds = self.profile.evaluation_seeds(EVALUATION_SEEDS)
        self.profile.bind_environment(spec.environment)
        ident = uuid.uuid4().hex
        with closing(self.connect()) as db, db:
            db.execute("INSERT INTO jobs VALUES (?,?,?,?,?,'queued',NULL,NULL,NULL)",
                       (ident, time.time(), canonical(spec.describe()), canonical(caps.describe()), canonical(seeds)))
        return ident

    def get(self, ident):
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            row = db.execute("SELECT spec,scope,seeds,state,request,error FROM jobs WHERE id=?", (ident,)).fetchone()
            if row is None:
                raise ValueError("Unknown training job")
            results = [dict(number=n, **json.loads(r)) for n, r in db.execute(
                       "SELECT number,result FROM iterations WHERE job=? ORDER BY number", (ident,))]
        spec, scope, seeds, state, request, error = row
        return dict(id=ident, spec=json.loads(spec), capabilities=json.loads(scope),
                    evaluation_seeds=json.loads(seeds), state=state, request=request, error=error,
                    completed=len(results), results=results)

    def list(self):
        with closing(self.connect()) as db:
            ids = [r[0] for r in db.execute("SELECT id FROM jobs ORDER BY created DESC LIMIT 100")]
        return [self.get(ident) for ident in ids]

    def request(self, ident, request):
        if request not in ("pause", "cancel"):
            raise ValueError("Invalid training request")
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state,request FROM jobs WHERE id=?", (ident,)).fetchone()
            if row is None:
                raise ValueError("Unknown training job")
            if row[0] in ("complete", "cancelled"):
                raise ValueError("Training job is terminal")
            if row[0] == "running":
                if row[1] == "cancel" and request == "pause":
                    raise ValueError("Cancellation is already requested")
                db.execute("UPDATE jobs SET request=? WHERE id=?", (request, ident))
            else:
                db.execute("UPDATE jobs SET state=?,request=NULL WHERE id=?",
                           ("paused" if request == "pause" else "cancelled", ident))

    def resume_queued(self, ident):
        """Explicitly resume a paused job without claiming an iteration."""
        with closing(self.connect()) as db,db:
            db.execute("BEGIN IMMEDIATE")
            changed=db.execute("UPDATE jobs SET state='queued',request=NULL WHERE id=? AND state='paused'",(ident,)).rowcount
            if changed!=1:
                raise ValueError("Training job is not paused")

    def recover(self, ident):
        """Only after confirming that the previous worker has stopped."""
        with closing(self.connect()) as db, db:
            changed = db.execute("""UPDATE jobs SET state=CASE WHEN request='cancel' THEN 'cancelled'
                                 ELSE 'paused' END,token=NULL,request=NULL,error='interrupted iteration'
                                 WHERE id=? AND state='running'""", (ident,)).rowcount
            if changed != 1:
                raise ValueError("Training job is not running")

    def run_one(self, ident, environment, factory, *, resume=True):
        if type(resume) is not bool:
            raise ValueError("Invalid resume flag")
        caps = capabilities_for(factory)
        token = uuid.uuid4().hex
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT spec,scope,seeds,state FROM jobs WHERE id=?", (ident,)).fetchone()
            if row is None:
                raise ValueError("Unknown training job")
            spec = TrainingSpec.parse(json.loads(row[0]))
            if environment != spec.environment or canonical(caps.describe()) != row[1]:
                raise ValueError("Training environment or capability scope mismatch")
            self.profile.check_environment(environment)
            if row[3] in ("complete", "cancelled") or row[3] == "paused" and not resume:
                return False
            if row[3] not in ("queued", "paused", "running"):
                raise ValueError("Invalid training job state")
            if db.execute("SELECT 1 FROM jobs WHERE state='running'").fetchone():
                raise RuntimeError("A training job is already claimed; recover only after its worker stops")
            seeds = tuple(json.loads(row[2]))
            if self.profile.evaluation_seeds(EVALUATION_SEEDS) != seeds:
                raise ValueError("Training benchmark scope changed")
            number, maximum = db.execute("SELECT COUNT(*),MAX(number) FROM iterations WHERE job=?", (ident,)).fetchone()
            if number and maximum != number - 1:
                raise RuntimeError("Training checkpoints are not contiguous")
            if number >= spec.iterations:
                raise RuntimeError("Training checkpoint count exceeds job specification")
            previous = db.execute("SELECT result FROM iterations WHERE job=? ORDER BY number DESC LIMIT 1",
                                  (ident,)).fetchone()
            db.execute("UPDATE jobs SET state='running',token=?,request=NULL,error=NULL WHERE id=?", (token, ident))
        try:
            model = PersistentExplorer(self.profile, environment, spec.explorer, caps)
            options = {}
            if spec.autonomous:
                from .pipeline import experiment_phase
                last = json.loads(previous[0]) if previous else None
                options["before_evaluation"] = lambda: experiment_phase(
                    self.profile, environment, factory, spec.goal, last)
            result = train_iteration(factory, self.profile, model, spec.goal, episodes=spec.episodes,
                                     max_steps=spec.max_steps, evaluation_seeds=seeds,
                                     allow_efficient_ties=spec.allow_efficient_ties, **options)
            summary = {k: result[k] for k in ("training_seeds", "evaluation_seeds", "coverage", "promotion_gate",
                       "baseline", "candidate_score", "candidate_skills", "promoted", "training_sessions",
                       "baseline_sessions", "candidate_sessions", "http_requests") if k in result}
            if spec.autonomous:
                from .pipeline import summarize_iteration
                summary["pipeline"] = summarize_iteration(result)
            with closing(self.connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                claimed = db.execute("SELECT request FROM jobs WHERE id=? AND token=? AND state='running'",
                                     (ident, token)).fetchone()
                if claimed is None:
                    raise RuntimeError("Training claim lost; iteration result not committed")
                state = ("complete" if number+1 == spec.iterations else "cancelled" if claimed[0] == "cancel"
                         else "paused" if claimed[0] == "pause" else "queued")
                db.execute("INSERT INTO iterations VALUES (?,?,?)", (ident, number, canonical(summary)))
                db.execute("UPDATE jobs SET state=?,token=NULL,request=NULL,error=NULL WHERE id=? AND token=?",
                           (state, ident, token))
            return True
        except BaseException as exc:
            with closing(self.connect()) as db, db:
                db.execute("""UPDATE jobs SET state=CASE WHEN request='cancel' THEN 'cancelled' ELSE 'paused' END,
                           token=NULL,request=NULL,error=? WHERE id=? AND token=?""",
                           (type(exc).__name__, ident, token))
            raise
