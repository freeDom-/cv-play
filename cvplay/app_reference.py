"""Managed bounded public-reference experiments on the local job queue.

Training and holdout are separate whole-phase claims. Neither silently
restarts after interruption. Detailed evidence remains in the artifact store.
"""
from contextlib import closing
from hashlib import sha256
from itertools import islice
import json
import sqlite3
import uuid

from .app_profiles import IDENT
from .app_research import available
from .reasoning_artifacts import DIGEST
from .storage import canonical
from .workspace_storage import lease,LOCK

FIELDS={"games","episodes","steps","repetitions","evaluation_episodes"}
MAX_RUNS=8
MAX_META=16384
MAX_REPORT=256*1024
MAX_ACTIONS=48000
STATES=("created","running-training","failed-training","ready","running-holdout","failed-holdout","complete")


def _implementation():
    if not available():
        raise ValueError("Install cv-play[neural] for extended reference experiments")
    try:
        from . import extended_reference
    except (ImportError,OSError) as exc:
        raise ValueError("Optional neural runtime unavailable") from exc
    return extended_reference


def _encode(value,limit):
    raw=canonical(value)
    if len(raw.encode())>limit:
        raise ValueError("Reference report exceeds storage budget")
    return raw,sha256(raw.encode()).hexdigest()


def _decode(raw,checksum,limit):
    if (type(raw) is not str or len(raw.encode())>limit
            or sha256(raw.encode()).hexdigest()!=checksum):
        raise ValueError("Reference report checksum differs")
    value=json.loads(raw)
    if canonical(value)!=raw:
        raise ValueError("Reference report is not canonical")
    return value


def _scope(body):
    if type(body) is not dict or set(body)!=FIELDS:
        raise ValueError("Invalid reference configuration")
    spec=_implementation().scope(**body)
    if spec["max_total_actions"]>MAX_ACTIONS:
        raise ValueError("Dashboard reference budget exceeded; use CLI for larger runs")
    return spec


def _training_summary(result):
    configs={c["id"]:c for c in result["scope"]["configurations"]}
    return dict(games={g:dict(selected=configs.get(row["selected"]),cost=row["cost"],
                             development=[r["development"]["summary"] for r in
                                          row["candidates"].get(row["selected"],[])])
                       for g,row in result["games"].items()},
                holdout_evaluated=False,promotion=False)


class DashboardReference:
    directory_name="reference-validation"
    db_name="reference.sqlite3"
    job_name="reference"
    run_key="reference_run"
    fields=FIELDS
    require_complete_holdout=False

    @staticmethod
    def _available():
        return available()

    @staticmethod
    def _scope(body):
        return _scope(body)

    @staticmethod
    def _implementation():
        return _implementation()

    @staticmethod
    def _training_summary(result):
        return _training_summary(result)

    @staticmethod
    def _max_runs():
        return MAX_RUNS

    def __init__(self,root,jobs):
        self.workspace=root
        self.root=root/self.directory_name
        self.jobs=jobs
        if self.root.is_symlink():
            raise ValueError("Invalid reference directory")
        self.root.mkdir(exist_ok=True)

    def _check(self):
        if self.root.is_symlink() or not self.root.is_dir() or self.root.resolve().parent!=self.workspace.resolve():
            raise ValueError("Invalid reference directory")

    def _path(self,ident):
        self._check()
        if type(ident) is not str or not IDENT.fullmatch(ident):
            raise KeyError("Unknown reference run")
        path=self.root/ident
        if path.is_symlink() or not path.is_dir() or path.resolve().parent!=self.root.resolve():
            raise KeyError("Unknown reference run")
        return path

    @classmethod
    def _connect(cls,path,write=False):
        dbpath=path/cls.db_name
        if dbpath.is_symlink() or not dbpath.is_file():
            raise ValueError("Invalid reference run database")
        db=sqlite3.connect(dbpath.resolve().as_uri()+("?mode=rw" if write else "?mode=ro"),uri=True,timeout=10)
        if not write:
            db.execute("PRAGMA query_only=ON")
        return db

    def _read(self,path,*,detail=True):
        with closing(self._connect(path)) as db:
            row=db.execute("SELECT CASE WHEN length(CAST(spec AS BLOB))<=? THEN spec END,checksum,CASE WHEN length(state)<=32 THEN state END,CASE WHEN length(artifact)<=64 THEN artifact END,CASE WHEN length(error)<=64 THEN error END,CASE WHEN ? AND length(CAST(report AS BLOB))<=? THEN report END,report_checksum,report IS NOT NULL FROM run WHERE id=1",
                           (MAX_META,detail,MAX_REPORT)).fetchone()
        if row is None:
            raise ValueError("Missing reference run")
        raw,check,state,artifact,error,report,report_check,has_report=row
        spec=_decode(raw,check,MAX_META)
        if type(spec) is not dict or not self.fields<=spec.keys() or spec!=self._scope({k:spec[k] for k in self.fields}):
            raise ValueError("Reference scope or runtime differs")
        needs_artifact=state in ("ready","running-holdout","failed-holdout","complete")
        if (state not in STATES or needs_artifact!=bool(artifact) or
                needs_artifact!=bool(has_report) or
                artifact is not None and not DIGEST.fullmatch(artifact)):
            raise ValueError("Reference phase boundary differs")
        out=dict(state=state,spec=spec,artifact=artifact,error=error,promotion=False)
        if detail:
            out["report"]=_decode(report,report_check,MAX_REPORT) if has_report else None
            if has_report and (type(out["report"]) is not dict or out["report"].get("promotion") is not False
                    or type(out["report"].get("holdout_evaluated")) is not bool
                    or state!="complete" and out["report"]["holdout_evaluated"]
                    or self.require_complete_holdout and state=="complete" and not out["report"]["holdout_evaluated"]):
                raise ValueError("Reference report phase differs")
        return out

    def list(self):
        self._check()
        if not self._available():
            return dict(available=False,runs=[])
        rows=[]
        for path in islice(self.root.iterdir(),self._max_runs()+1):
            if len(rows)>=self._max_runs():
                break
            if not IDENT.fullmatch(path.name):
                continue
            try:
                row=self._read(self._path(path.name),detail=False)
                rows.append(dict(id=path.name,state=row["state"],games=row["spec"]["games"]))
            except (KeyError,ValueError,OSError,RuntimeError,sqlite3.Error):
                rows.append(dict(id=path.name,state="unavailable",games=[]))
        return dict(available=True,runs=sorted(rows,key=lambda r:r["id"]))

    def create(self,body):
        with self.jobs.idle(),lease(self.root):
            self._check()
            spec=self._scope(body)
            if sum(1 for _ in islice(self.root.iterdir(),self._max_runs()+1) if _.name!=LOCK)>=self._max_runs():
                raise ValueError("Reference run limit reached")
            ident=uuid.uuid4().hex
            path=self.root/ident
            path.mkdir()
            raw,check=_encode(spec,MAX_META)
            with closing(sqlite3.connect(path/self.db_name)) as db,db:
                db.execute("CREATE TABLE run (id INTEGER PRIMARY KEY CHECK(id=1),spec TEXT NOT NULL,checksum TEXT NOT NULL,state TEXT NOT NULL,artifact TEXT,error TEXT,report TEXT,report_checksum TEXT)")
                db.execute("INSERT INTO run VALUES (1,?,?,'created',NULL,NULL,NULL,NULL)",(raw,check))
            return self.get(ident)

    def get(self,ident):
        return dict(id=ident,**self._read(self._path(ident)))

    def advance(self,ident,body):
        if type(body) is not dict or set(body)!={"holdout"} or type(body["holdout"]) is not bool:
            raise ValueError("Explicit reference phase authorization required")
        holdout=body["holdout"]
        expected="ready" if holdout else "created"
        claim="running-holdout" if holdout else "running-training"
        with self.jobs.idle():
            path=self._path(ident)
            row=self._read(path)
            if row["state"]!=expected:
                raise ValueError("Reference phase unavailable")
            spec=row["spec"]
            def task(stop,progress):
                with lease(path):
                    with closing(self._connect(path,True)) as db,db:
                        db.execute("BEGIN IMMEDIATE")
                        if db.execute("UPDATE run SET state=? WHERE id=1 AND state=?",(claim,expected)).rowcount!=1:
                            raise RuntimeError("Reference phase claim lost")
                    try:
                        progress(**{self.run_key:ident},phase="holdout" if holdout else "training")
                        impl=self._implementation()
                        if holdout:
                            result=impl.evaluate(path/"artifact",row["artifact"],authorize=True)
                            artifact=row["artifact"]
                            summary=impl.summary(result)
                        else:
                            result=impl.train(path/"artifact",**{k:spec[k] for k in self.fields})
                            artifact=result["artifact"]
                            summary=self._training_summary(result)
                        if (result["scope"]!=spec or result["promotion"] is not False
                                or result["artifact"]!=artifact
                                or type(result["holdout_evaluated"]) is not bool
                                or not holdout and result["holdout_evaluated"]
                                or self.require_complete_holdout and holdout and not result["holdout_evaluated"]
                                or type(artifact) is not str or not DIGEST.fullmatch(artifact)):
                            raise ValueError("Reference experiment scope differs")
                        raw,check=_encode(summary,MAX_REPORT)
                        state="complete" if holdout else "ready"
                        with closing(self._connect(path,True)) as db,db:
                            db.execute("BEGIN IMMEDIATE")
                            if db.execute("UPDATE run SET state=?,artifact=?,report=?,report_checksum=? WHERE id=1 AND state=?",
                                          (state,artifact,raw,check,claim)).rowcount!=1:
                                raise RuntimeError("Reference phase claim lost")
                    except BaseException as exc:
                        with closing(self._connect(path,True)) as db,db:
                            db.execute("UPDATE run SET state=?,error=? WHERE id=1 AND state=?",
                                       ("failed-holdout" if holdout else "failed-training",type(exc).__name__[:64],claim))
                        raise
                    return dict(**{self.run_key:ident},state=state,promotion=False)
            return self.jobs.start(self.job_name+("-holdout" if holdout else "-training"),task,cancellable=False)
