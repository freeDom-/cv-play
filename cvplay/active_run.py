"""Durable per-game active training orchestration.

The existing cooperative OS file lease prevents concurrent local writers.
Completed game reports and state boundaries commit together in SQLite.
Scratch training is disposable; a crash does not resume a partial game.
Recovery requires an explicit command and an available lease. Holdout is
a separate, explicitly authorized operation, never automatically retried.
"""
from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile

from . import active_experiment as experiment,resources
from .reasoning_artifacts import ReasoningArtifacts,MAX_ARTIFACT_BYTES,DIGEST
from .semantic_memory import digest
from .storage import canonical
from .workspace_storage import lease

MAX_META=16384
WORKER_MIB=512
MIN_SCRATCH_MIB=512
STATES=("created","running-training","failed-training","ready",
        "running-holdout","failed-holdout","complete")


def _encode(value,limit=MAX_ARTIFACT_BYTES):
    raw=canonical(value)
    if len(raw.encode())>limit:
        raise ValueError("Active run storage budget exceeded")
    return raw,digest(value)


def _decode(raw,checksum,limit=MAX_ARTIFACT_BYTES):
    if type(raw) is not str or len(raw.encode())>limit:
        raise ValueError("Active run storage budget exceeded")
    value=json.loads(raw)
    if digest(value)!=checksum or canonical(value)!=raw:
        raise ValueError("Active run checksum differs")
    return value


def _spec(spec):
    if (type(spec) is not dict or not {"games","stages","seed"}<=spec.keys()
            or type(spec["stages"]) is not list or not 2<=len(spec["stages"])<=experiment.MAX_STAGES
            or any(type(s) is not dict or set(s)!={"horizon","episodes","updates_per_episode","seeds"} for s in spec["stages"])):
        raise ValueError("Invalid active run scope")
    stages=spec["stages"]
    if spec!=experiment.scope(spec["games"],[s["horizon"] for s in stages],
                              stages[0]["episodes"],stages[0]["updates_per_episode"],spec["seed"]):
        raise ValueError("Active run scope or runtime differs")
    return spec


def admission(spec,*,memory_mib=None):
    if memory_mib is not None and (type(memory_mib) is not int or not WORKER_MIB<=memory_mib<=65536):
        raise ValueError("Invalid active run memory estimate")
    estimate=resources.plan(resources.discover(cuda=False),
                  episodes=sum(s["episodes"] for s in spec["stages"]),
                  workers=1,worker_mib=WORKER_MIB,memory_budget_mib=memory_mib,device="cpu")
    free=shutil.disk_usage(tempfile.gettempdir()).free//(1024**2)
    if free<MIN_SCRATCH_MIB:
        raise ValueError("Insufficient active run scratch disk space")
    return dict(estimate,scratch_free_mib=free,min_scratch_mib=MIN_SCRATCH_MIB,hard_disk_limit=False)


class ActiveRun:
    def __init__(self,root):
        self.root=Path(root)
        self.path=self.root/"active-run.sqlite3"

    def connect(self,write=False):
        if (self.root.is_symlink() or not self.root.is_dir() or
                self.path.is_symlink() or not self.path.is_file()):
            raise ValueError("Expected existing dedicated active run")
        db=sqlite3.connect(self.path.resolve().as_uri()+("?mode=rw" if write else "?mode=ro"),uri=True,timeout=10)
        if not write:
            db.execute("PRAGMA query_only=ON")
        return db

    @classmethod
    def create(cls,root,*,games,horizons,episodes,updates,seed):
        spec=experiment.scope(games,horizons,episodes,updates,seed)
        raw,checksum=_encode(spec,MAX_META)
        run=cls(root)
        run.root.mkdir(parents=True,exist_ok=False)
        with closing(sqlite3.connect(run.path)) as db,db:
            db.execute("CREATE TABLE run (id INTEGER PRIMARY KEY CHECK(id=1),spec TEXT NOT NULL,checksum TEXT NOT NULL,state TEXT NOT NULL,error TEXT,artifact TEXT,holdout TEXT,holdout_checksum TEXT)")
            db.execute("CREATE TABLE games (name TEXT PRIMARY KEY,report TEXT NOT NULL,checksum TEXT NOT NULL)")
            db.execute("INSERT INTO run VALUES (1,?,?,'created',NULL,NULL,NULL,NULL)",(raw,checksum))
        return run

    def _read(self,db):
        row=db.execute("""SELECT CASE WHEN length(CAST(spec AS BLOB))<=? THEN spec END,checksum,
                          CASE WHEN length(state)<=32 THEN state END,
                          CASE WHEN length(error)<=64 THEN error END,
                          CASE WHEN length(artifact)<=64 THEN artifact END,
                          CASE WHEN length(CAST(holdout AS BLOB))<=? THEN holdout END,holdout_checksum,
                          holdout IS NOT NULL FROM run WHERE id=1""",(MAX_META,MAX_ARTIFACT_BYTES)).fetchone()
        if row is None:
            raise ValueError("Active run metadata missing")
        raw,checksum,state,error,artifact,holdout,hcheck,present=row
        spec=_spec(_decode(raw,checksum,MAX_META))
        if (state not in STATES or error is not None and (type(error) is not str or len(error)>64)
                or artifact is not None and (type(artifact) is not str or not DIGEST.fullmatch(artifact))
                or bool(present)!=(state=="complete") or bool(hcheck)!=bool(present)):
            raise ValueError("Invalid active run state")
        count,size=db.execute("SELECT COUNT(*),COALESCE(SUM(length(CAST(report AS BLOB))),0) FROM games").fetchone()
        if count>len(spec["games"]) or size>MAX_ARTIFACT_BYTES:
            raise ValueError("Active run report budget exceeded")
        games={name:_decode(data,check) for name,data,check in db.execute("SELECT name,report,checksum FROM games")}
        if set(games)!=set(spec["games"][:len(games)]):
            raise ValueError("Active run completed game boundaries differ")
        finished=len(games)==len(spec["games"])
        if finished!=(state in ("ready","running-holdout","failed-holdout","complete")) or finished!=(artifact is not None):
            raise ValueError("Active run phase differs from completed boundaries")
        result=_decode(holdout,hcheck) if present else None
        if result is not None and (type(result) is not dict or result.get("promotion") is not False
                or result.get("holdout_evaluated") is not True or type(result.get("games")) is not dict
                or set(result["games"])!=set(spec["games"])):
            raise ValueError("Invalid completed active holdout report")
        return spec,state,error,artifact,games,result

    def overview(self):
        # Polling the dashboard list need not decode full historic reports.
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            row=db.execute("SELECT CASE WHEN length(CAST(spec AS BLOB))<=? THEN spec END,checksum,CASE WHEN length(state)<=32 THEN state END FROM run WHERE id=1",(MAX_META,)).fetchone()
            if row is None:
                raise ValueError("Active run metadata missing")
            spec=_spec(_decode(row[0],row[1],MAX_META))
            state=row[2]
            names=[r[0] for r in db.execute("SELECT name FROM games LIMIT ?",(len(spec["games"])+1,))]
            if state not in STATES or set(names)!=set(spec["games"][:len(names)]) or len(names)>len(spec["games"]):
                raise ValueError("Invalid active run boundaries")
            if (len(names)==len(spec["games"]))!=(state in ("ready","running-holdout","failed-holdout","complete")):
                raise ValueError("Invalid active run phase")
        return dict(state=state,completed=len(names),total=len(spec["games"]))

    def status(self):
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            spec,state,error,artifact,games,result=self._read(db)
        summaries={}
        for name,record in games.items():
            stages=[]
            for stage in record["stages"]:
                stages.append(dict(stage=stage["stage"],metrics=stage["metrics"],
                                   development=stage["development"]["summary"],
                                   train_development_overlap=stage["train_development_overlap"]))
            summaries[name]=stages
        return dict(spec=spec,state=state,error=error,artifact=artifact,completed=len(games),
                    total=len(spec["games"]),games=summaries,holdout=result,
                    holdout_evaluated=state=="complete",promotion=False,
                    recovery_boundary="completed-game")

    def _phase(self,expected,claim):
        with closing(self.connect(True)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            spec,state,error,artifact,games,result=self._read(db)
            if state!=expected:
                raise ValueError("Active run phase unavailable")
            db.execute("UPDATE run SET state=?,error=NULL WHERE id=1",(claim,))
        return spec,artifact,games

    def advance(self,*,holdout=False,memory_mib=None,cancelled=None,progress=None):
        if (type(holdout) is not bool or any(fn is not None and not callable(fn) for fn in (cancelled,progress))
                or holdout and cancelled is not None):
            raise ValueError("Explicit active phase authorization required")
        with lease(self.root):
            current=self.status()
            expected="ready" if holdout else "created"
            if current["state"]!=expected:
                raise ValueError("Active run phase unavailable")
            if cancelled is not None and cancelled():
                return dict(current,cancelled=True,allocation=None)
            allocation=admission(current["spec"],memory_mib=memory_mib)
            if cancelled is not None and cancelled():
                return dict(current,cancelled=True,allocation=allocation)
            claim="running-holdout" if holdout else "running-training"
            spec,artifact,games=self._phase(expected,claim)
            try:
                if holdout:
                    payload=ReasoningArtifacts(self.root).load(experiment.KIND,artifact)
                    if payload!=dict(scope=spec,games=games,holdout_evaluated=False,promotion=False):
                        raise ValueError("Active run frozen artifact differs")
                    result=experiment.evaluate(self.root,artifact)
                    if (result.get("holdout_evaluated") is not True or result.get("promotion") is not False
                            or set(result["games"])!=set(spec["games"])):
                        raise ValueError("Incomplete active holdout result")
                    data,check=_encode(experiment.summary(result))
                    with closing(self.connect(True)) as db,db:
                        db.execute("BEGIN IMMEDIATE")
                        if db.execute("UPDATE run SET state='complete',holdout=?,holdout_checksum=? WHERE id=1 AND state=?",
                                      (data,check,claim)).rowcount!=1:
                            raise RuntimeError("Active run claim lost")
                else:
                    name=spec["games"][len(games)]
                    with tempfile.TemporaryDirectory(prefix="cv-play-active-run-") as directory:
                        record,_,_=experiment._build_game(name,spec,Path(directory)/name,
                                                         cancelled=cancelled,progress=progress)
                    experiment.cancellation_point(cancelled)
                    data,check=_encode(record)
                    games[name]=record
                    if len(games)==len(spec["games"]):
                        artifact=ReasoningArtifacts(self.root).save(experiment.KIND,
                            dict(scope=spec,games=games,holdout_evaluated=False,promotion=False))
                    else:
                        _encode(games)
                    with closing(self.connect(True)) as db,db:
                        db.execute("BEGIN IMMEDIATE")
                        if db.execute("SELECT state FROM run WHERE id=1").fetchone()!=(claim,):
                            raise RuntimeError("Active run claim lost")
                        db.execute("INSERT INTO games VALUES (?,?,?)",(name,data,check))
                        db.execute("UPDATE run SET state=?,artifact=? WHERE id=1",
                                   ("ready" if artifact else "created",artifact))
            except BaseException as exc:
                next_state=("created" if not holdout and isinstance(exc,experiment.ActiveCancelled) else
                            "failed-holdout" if holdout else "failed-training")
                with closing(self.connect(True)) as db,db:
                    db.execute("UPDATE run SET state=?,error=? WHERE id=1 AND state=?",
                               (next_state,type(exc).__name__[:64],claim))
                if not holdout and isinstance(exc,experiment.ActiveCancelled):
                    return dict(self.status(),allocation=allocation,cancelled=True)
                raise
            return dict(self.status(),allocation=allocation,cancelled=False)

    def recover(self):
        """Explicitly abandon an interrupted training claim, never holdout."""
        with lease(self.root):
            with closing(self.connect(True)) as db,db:
                db.execute("BEGIN IMMEDIATE")
                _,state,_,_,_,_=self._read(db)
                if state not in ("running-training","failed-training"):
                    raise ValueError("Only interrupted training can be recovered")
                db.execute("UPDATE run SET state='created',error=NULL WHERE id=1")
        return self.status()
