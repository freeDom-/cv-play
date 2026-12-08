"""Durable, bounded offline learning orchestration across trusted algorithms.

Training, development selection and final holdout are distinct claims. A failed
or interrupted claim is not silently retried; use a new run until exact recovery
is implemented. No cross-game score comparison or automatic promotion.
"""
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import sqlite3

from .storage import canonical

MAX_REPORT = 2 * 1024 * 1024


@dataclass(frozen=True)
class LearningSpec:
    algorithm: str
    episodes: int
    seed: int = 0
    device: str = "cpu"

    def __post_init__(self):
        if type(self.algorithm) is not str or self.algorithm not in ("relative","dqn","actor-critic"):
            raise ValueError("Unknown orchestration algorithm")
        minimum, maximum = {"relative":(8,8),"dqn":(8,128),"actor-critic":(16,512)}[self.algorithm]
        if (type(self.episodes) is not int or not minimum<=self.episodes<=maximum or
                type(self.seed) is not int or not 0<=self.seed<=10**9 or
                self.device not in ("cpu","cuda")):
            raise ValueError("Invalid orchestration budget or device")
        if self.algorithm=="relative" and (self.seed!=0 or self.device!="cpu"):
            raise ValueError("Relative relay uses fixed public seeds and CPU")

    @property
    def game(self):
        return {"relative":"benchmark-v2-relay","dqn":"neural-chain",
                "actor-critic":"actor-challenge"}[self.algorithm]


def _train(root,spec):
    if spec.algorithm=="relative":
        from .benchmark_v2 import train_v2
        report=train_v2(root)
        manifest=report["manifest"]
        return dict(candidate=manifest["policy_sha256"],manifest=manifest,
                    internal_version=manifest["champion_version"])
    if spec.algorithm=="dqn":
        from .dqn import train_dqn as train
    else:
        from .actor_training import train_actor as train
    report=train(root,episodes=spec.episodes,seed=spec.seed,device=spec.device)
    return dict(candidate=report["checkpoint"],internal_version=None)


def _evaluate(root,spec,trained,split):
    if spec.algorithm=="relative":
        from .benchmark_v2 import evaluate_v2
        report=evaluate_v2(root,split=split)
        if report["manifest"]!=trained["manifest"] or report["policy_sha256"]!=trained["candidate"]:
            raise ValueError("Frozen relative candidate changed")
        return report
    if spec.algorithm=="dqn":
        from .dqn import evaluate_dqn as evaluate
    else:
        from .actor_training import evaluate_actor as evaluate
    report=evaluate(root,trained["candidate"],split=split,device=spec.device)
    if report["checkpoint"]!=trained["candidate"]:
        raise ValueError("Frozen neural candidate changed")
    return report


def _gate(report,split):
    if report.get("split")!=split or report.get("promotion") is not False:
        raise ValueError("Unexpected evaluation scope")
    if report.get("initial_frame_overlap",0)!=0 or report.get("initial_baseline_verified",True) is not True:
        return False
    summary=report["summary"]
    if set(summary) not in ({"initial","candidate","random"},{"empty","candidate","random"}):
        raise ValueError("Unexpected benchmark arms")
    values=[row["mean_reward"] for row in summary.values()]
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in values):
        return False
    results=report.get("results")
    seeds=report.get("seeds")
    if (not isinstance(results,dict) or set(results)!=set(summary) or
            not isinstance(seeds,list) or not seeds or len(set(seeds))!=len(seeds)):
        raise ValueError("Invalid paired evaluation evidence")
    for name,rows in results.items():
        if not isinstance(rows,list) or [row["seed"] for row in rows]!=seeds:
            raise ValueError("Evaluation seed pairing differs")
        for row in rows:
            if row["unknown_rewards"]:
                return False
            # The intentionally empty comparator may stop without an action.
            # Only this zero-step comparator may contribute a zero score
            # without a native reward; do not extend this to actual actions.
            if name=="empty" and row.get("steps")==0 and row["reward"] is None:
                continue
            if type(row["reward"]) not in (int,float) or not math.isfinite(row["reward"]):
                return False
    if any(len({rows[i]["initial_frame"] for rows in results.values()})!=1 for i in range(len(seeds))):
        raise ValueError("Evaluation initial frames differ")
    candidate=summary["candidate"]
    return (candidate["terminal_rate"]==1 and
            candidate["mean_reward"]>max(row["mean_reward"] for name,row in summary.items() if name!="candidate"))


def _encode(value):
    data=canonical(value)
    if len(data.encode())>MAX_REPORT:
        raise ValueError("Learning report exceeds budget")
    return data


class LearningRun:
    def __init__(self,root):
        self.root=Path(root)
        self.path=self.root/"learning.sqlite3"

    def connect(self,write=False):
        if (not self.root.is_dir() or self.root.is_symlink() or
                not self.path.is_file() or self.path.is_symlink()):
            raise ValueError("Expected existing dedicated learning run")
        db=sqlite3.connect(self.path.resolve().as_uri()+("?mode=rw" if write else "?mode=ro"),
                           uri=True,timeout=10)
        if not write:
            db.execute("PRAGMA query_only=ON")
        return db

    @classmethod
    def create(cls,root,spec):
        if type(spec) is not LearningSpec:
            raise ValueError("Expected learning specification")
        run=cls(root)
        run.root.mkdir(parents=True,exist_ok=False)
        with closing(sqlite3.connect(run.path)) as db,db:
            db.execute("CREATE TABLE run (id INTEGER PRIMARY KEY CHECK(id=1), spec TEXT NOT NULL, state TEXT NOT NULL, trained TEXT, development TEXT, holdout TEXT, error TEXT)")
            db.execute("INSERT INTO run VALUES (1,?,'created',NULL,NULL,NULL,NULL)",(_encode(asdict(spec)),))
        return run

    def status(self):
        with closing(self.connect()) as db:
            row=db.execute("SELECT spec,state,CASE WHEN length(CAST(trained AS BLOB))<=2097152 THEN trained END,CASE WHEN length(CAST(development AS BLOB))<=2097152 THEN development END,CASE WHEN length(CAST(holdout AS BLOB))<=2097152 THEN holdout END,error FROM run WHERE id=1").fetchone()
        if row is None:
            raise ValueError("Learning run is missing")
        spec,state,trained,development,holdout,error=row
        spec=LearningSpec(**json.loads(spec))
        return dict(schema_version=1,spec=asdict(spec),game=spec.game,state=state,
                    trained=json.loads(trained) if trained else None,
                    development=json.loads(development) if development else None,
                    holdout=json.loads(holdout) if holdout else None,error=error,
                    automatic_promotion=False)

    def advance(self,*,holdout=False):
        if type(holdout) is not bool:
            raise ValueError("Invalid holdout authorization")
        with closing(self.connect(True)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT spec,state,trained,development FROM run WHERE id=1").fetchone()
            if row is None:
                raise ValueError("Learning run is missing")
            spec,state,trained,development=row
            spec=LearningSpec(**json.loads(spec))
            phase={"created":"train","trained":"development","accepted":"holdout"}.get(state)
            if phase is None or holdout!=(phase=="holdout"):
                raise ValueError("Learning phase unavailable; holdout requires accepted development and explicit authorization")
            trained=json.loads(trained) if trained else None
            development=json.loads(development) if development else None
            db.execute("UPDATE run SET state=?,error=NULL WHERE id=1",("running-"+phase,))
        try:
            root=self.root/"candidate"
            if phase=="train":
                result=_train(root,spec)
                column,next_state="trained","trained"
            elif phase=="development":
                result=_evaluate(root,spec,trained,phase)
                column,next_state="development","accepted" if _gate(result,phase) else "rejected"
            else:
                # The candidate and development decision must still match.
                current=_evaluate(root,spec,trained,"development")
                if current!=development or not _gate(current,"development"):
                    raise ValueError("Development evidence changed")
                result=_evaluate(root,spec,trained,phase)
                column,next_state="holdout","validated" if _gate(result,phase) else "holdout-rejected"
            data=_encode(result)
            with closing(self.connect(True)) as db,db:
                changed=db.execute(f"UPDATE run SET {column}=?,state=? WHERE id=1 AND state=?",
                                   (data,next_state,"running-"+phase)).rowcount
                if changed!=1:
                    raise RuntimeError("Learning claim lost")
        except BaseException as exc:
            with closing(self.connect(True)) as db,db:
                db.execute("UPDATE run SET state='failed',error=? WHERE id=1 AND state=?",
                           (type(exc).__name__,"running-"+phase))
            raise
        return self.status()
