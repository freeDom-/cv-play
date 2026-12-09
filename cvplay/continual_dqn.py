"""Append-only verified native replay and atomic CPU DQN update recovery.

Source recordings remain external and read-only. A stage may add verified
episodes only at a completed boundary. Numeric model, target, Adam and RNG
are committed together with the replay manifest and cursor. No implicit
rollouts, holdout access, live input or policy promotion.
"""
from contextlib import closing
from pathlib import Path
import json
import platform
import random
import sqlite3
import sys

from PIL import __version__ as pillow_version

from .algorithms import create_algorithm
from .dqn import DQNTrainer,BATCH
from .dqn_resume import checkpoint,restore,MAX_BYTES as OPTIMIZER_BYTES
from .long_horizon import _sequence
from .neural import validate_seed
from .neural_training import game_scope,state_digest,NeuralCheckpoints
from .replay import _episode,SESSION,DIGEST,MAX_TRANSITIONS,MAX_BYTES
from .semantic_memory import ReadOnlySource,_separate,digest
from .storage import Profile,canonical

MAX_STAGES=16
MAX_SESSIONS=128
MAX_STAGE_SESSIONS=8
MAX_STAGE_UPDATES=64
MAX_ADVANCE=16
MAX_META_BYTES=256*1024


def _runtime():
    return dict(python=list(sys.version_info[:3]),platform=sys.platform,
                machine=platform.machine(),pillow=pillow_version,device="cpu")


def _sessions(sessions):
    if (type(sessions) not in (tuple,list) or not 1<=len(sessions)<=MAX_STAGE_SESSIONS
            or any(type(s) is not str or not SESSION.fullmatch(s) for s in sessions)
            or len(set(sessions))!=len(sessions)):
        raise ValueError("Invalid continual replay session list")
    return list(sessions)


def _updates(updates):
    if type(updates) is not int or not 1<=updates<=MAX_STAGE_UPDATES:
        raise ValueError("Invalid continual stage update budget")
    return updates


def _read_session(source,session,scope=None):
    if (source.root/"sessions"/session).is_symlink():
        raise ValueError("Continual replay source session must be local")
    raw,rows,size=_episode(source,session)
    _sequence(rows)
    expected,caps=game_scope(source,raw["environment"])
    if (expected["algorithm"]!="neural-v1" or raw["capabilities"]!=caps.describe()
            or rows[0].step!=0 or scope is not None and expected!=scope):
        raise ValueError("Continual DQN requires matching key-only native replay")
    record=dict(session=session,sha256=digest([r.describe() for r in rows]),
                transitions=len(rows),bytes=size)
    return expected,record,rows


def _meta(meta):
    if (type(meta) is not dict or set(meta)!={"schema_version","scope","runtime","seed",
                     "initial_state_sha256","cursor","stages"} or
            type(meta["schema_version"]) is not int or meta["schema_version"]!=1
            or meta["runtime"]!=_runtime() or type(meta["scope"]) is not dict
            or meta["scope"].get("algorithm")!="neural-v1"
            or type(meta["initial_state_sha256"]) is not str
            or not DIGEST.fullmatch(meta["initial_state_sha256"])):
        raise ValueError("Invalid continual replay scope or runtime")
    validate_seed(meta["seed"])
    from .neural_training import GAMES
    from .neural import ENCODER
    from .actions import capabilities_for
    scope=meta["scope"]
    game=scope.get("environment")
    if type(game) is not str or game not in GAMES:
        raise ValueError("Invalid continual replay environment")
    caps=capabilities_for(GAMES[game][0])
    if (caps.extended or not caps.keys or game=="actor-challenge"
            or scope!=dict(schema_version=1,algorithm="neural-v1",encoder=ENCODER,
                          environment=game,capabilities=caps.describe())):
        raise ValueError("Invalid continual replay capabilities")
    stages=meta["stages"]
    if type(stages) is not list or not 1<=len(stages)<=MAX_STAGES:
        raise ValueError("Invalid continual stage count")
    ids=set()
    steps=size=target=0
    for stage in stages:
        if type(stage) is not dict or set(stage)!={"sessions","updates"}:
            raise ValueError("Invalid continual stage")
        target+=_updates(stage["updates"])
        entries=stage["sessions"]
        if type(entries) is not list or not 1<=len(entries)<=MAX_STAGE_SESSIONS:
            raise ValueError("Invalid continual stage session count")
        for entry in entries:
            if (type(entry) is not dict or set(entry)!={"session","sha256","transitions","bytes"}
                    or type(entry["session"]) is not str or not SESSION.fullmatch(entry["session"])
                    or entry["session"] in ids or type(entry["sha256"]) is not str
                    or not DIGEST.fullmatch(entry["sha256"])
                    or type(entry["transitions"]) is not int or not 1<=entry["transitions"]<=1000
                    or type(entry["bytes"]) is not int or not 1<=entry["bytes"]<=MAX_BYTES):
                raise ValueError("Invalid continual replay entry")
            ids.add(entry["session"])
            steps+=entry["transitions"]
            size+=entry["bytes"]
    cursor=meta["cursor"]
    if (len(ids)>MAX_SESSIONS or steps>MAX_TRANSITIONS or size>MAX_BYTES
            or type(cursor) is not int or not target-stages[-1]["updates"]<=cursor<=target):
        raise ValueError("Continual replay capacity or cursor exceeded")
    return target,steps,size


def _encoded(meta):
    _meta(meta)
    raw=canonical(meta)
    if len(raw.encode())>MAX_META_BYTES:
        raise ValueError("Continual metadata exceeds budget")
    return raw


class ContinualDQN:
    def __init__(self,root):
        self.root=Path(root)
        self.path=self.root/"continual.sqlite3"

    def _connect(self,write=False):
        if self.root.is_symlink() or self.path.is_symlink() or not self.path.is_file():
            raise ValueError("Expected existing dedicated continual run")
        db=sqlite3.connect(self.path.resolve().as_uri()+("?mode=rw" if write else "?mode=ro"),
                           uri=True,timeout=10)
        if not write:
            db.execute("PRAGMA query_only=ON")
        return db

    @classmethod
    def create(cls,root,source,sessions,*,updates=8,seed=0):
        validate_seed(seed)
        _updates(updates)
        sessions=_sessions(sessions)
        run=cls(root)
        _separate(source,run.root)
        reader=ReadOnlySource(source)
        scope=None
        records=[]
        for session in sessions:
            scope,record,_=_read_session(reader,session,scope)
            records.append(record)
        policy=create_algorithm("neural-v1",keys=tuple(scope["capabilities"]["keys"]),seed=seed,device="cpu")
        trainer=DQNTrainer(policy)
        rng=random.Random(seed)
        meta=dict(schema_version=1,scope=scope,runtime=_runtime(),seed=seed,
                  initial_state_sha256=state_digest(policy),cursor=0,
                  stages=[dict(sessions=records,updates=updates)])
        raw=_encoded(meta)
        ident,data=checkpoint(trainer,rng)
        run.root.mkdir(parents=True,exist_ok=False)
        with closing(sqlite3.connect(run.path)) as db,db:
            db.execute("CREATE TABLE state (id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER NOT NULL, metadata TEXT NOT NULL, checksum TEXT NOT NULL, optimizer TEXT NOT NULL, data BLOB NOT NULL)")
            db.execute("INSERT INTO state VALUES (1,0,?,?,?,?)",(raw,digest(meta),ident,data))
        return run

    def _load(self):
        with closing(self._connect()) as db:
            row=db.execute("SELECT revision,CASE WHEN length(CAST(metadata AS BLOB))<=? THEN metadata END,checksum,optimizer,CASE WHEN length(data)<=? THEN data END FROM state WHERE id=1",
                           (MAX_META_BYTES,OPTIMIZER_BYTES)).fetchone()
        if row is None:
            raise ValueError("Missing continual checkpoint")
        revision,raw,checksum,ident,data=row
        if type(revision) is not int or not 0<=revision<=MAX_STAGES*(MAX_STAGE_UPDATES+1) or not isinstance(raw,str):
            raise ValueError("Invalid continual checkpoint revision")
        meta=json.loads(raw)
        if digest(meta)!=checksum or _encoded(meta)!=raw:
            raise ValueError("Continual metadata checksum differs")
        if revision!=meta["cursor"]+len(meta["stages"])-1:
            raise ValueError("Continual revision/cursor differs")
        trainer,rng=restore(ident,data,expected_keys=meta["scope"]["capabilities"]["keys"])
        if trainer.updates!=meta["cursor"] or trainer.policy.seed!=meta["seed"]:
            raise ValueError("Continual optimizer cursor differs")
        return revision,checksum,ident,meta,trainer,rng

    def _save(self,revision,checksum,old,meta,trainer,rng):
        raw=_encoded(meta)
        ident,data=checkpoint(trainer,rng)
        if trainer.updates!=meta["cursor"]:
            raise ValueError("Continual update boundary differs")
        with closing(self._connect(True)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            count=db.execute("UPDATE state SET revision=?,metadata=?,checksum=?,optimizer=?,data=? WHERE id=1 AND revision=? AND checksum=? AND optimizer=?",
                (revision+1,raw,digest(meta),ident,data,revision,checksum,old)).rowcount
            if count!=1:
                raise RuntimeError("Continual checkpoint changed; reopen run")
        return ident

    def _replay(self,source,meta):
        _separate(source,self.root)
        reader=ReadOnlySource(source)
        expected,_=game_scope(reader,meta["scope"]["environment"])
        if expected!=meta["scope"]:
            raise ValueError("Continual replay source scope differs")
        items=[]
        size=0
        for stage in meta["stages"]:
            for entry in stage["sessions"]:
                _,actual,rows=_read_session(reader,entry["session"],expected)
                if actual!=entry:
                    raise ValueError("Continual replay source evidence changed")
                size+=actual["bytes"]
                if len(items)+len(rows)>MAX_TRANSITIONS or size>MAX_BYTES:
                    raise ValueError("Continual replay capacity exceeded")
                items.extend(rows)
        return reader,items

    def append(self,source,sessions,*,updates=8):
        sessions=_sessions(sessions)
        _updates(updates)
        revision,checksum,ident,meta,trainer,rng=self._load()
        target,_,_=_meta(meta)
        if meta["cursor"]!=target:
            raise ValueError("Complete the current continual stage before appending")
        reader,_=self._replay(source,meta)
        known={e["session"] for stage in meta["stages"] for e in stage["sessions"]}
        if known.intersection(sessions):
            raise ValueError("Continual replay session already admitted")
        entries=[]
        for session in sessions:
            _,entry,_=_read_session(reader,session,meta["scope"])
            entries.append(entry)
        meta["stages"].append(dict(sessions=entries,updates=updates))
        self._save(revision,checksum,ident,meta,trainer,rng)
        return dict(self.status(),source_revalidated=True)

    def advance(self,source,*,updates=1):
        if type(updates) is not int or not 1<=updates<=MAX_ADVANCE:
            raise ValueError("Invalid continual advance budget")
        revision,checksum,ident,meta,trainer,rng=self._load()
        target,_,_=_meta(meta)
        if meta["cursor"]==target:
            raise ValueError("Continual stage is already complete")
        _,items=self._replay(source,meta)
        for _ in range(min(updates,target-meta["cursor"])):
            trainer.update(rng.sample(items,min(BATCH,len(items))))
            # Fail before persisting a nonfinite optimizer/model boundary.
            # The numeric restore validates weights, Adam moments and RNG.
            next_ident,next_data=checkpoint(trainer,rng)
            restore(next_ident,next_data,expected_keys=trainer.policy.keys)
            meta["cursor"]+=1
            ident=self._save(revision,checksum,ident,meta,trainer,rng)
            checksum=digest(meta)
            revision+=1
        return dict(self.status(),source_revalidated=True)

    def status(self):
        revision,_,ident,meta,trainer,_=self._load()
        target,steps,size=_meta(meta)
        return dict(metadata=meta,revision=revision,optimizer_sha256=ident,
                    policy_sha256=state_digest(trainer.policy),target_updates=target,
                    replay_transitions=steps,replay_bytes=size,
                    stage_complete=meta["cursor"]==target,
                    source_revalidated=False,promotion=False,holdout_evaluated=False)

    def export(self,source,destination):
        _separate(source,destination)
        _separate(self.root,destination)
        _,_,ident,meta,trainer,_=self._load()
        target,_,_=_meta(meta)
        if meta["cursor"]!=target:
            raise ValueError("Export requires a completed continual stage")
        self._replay(source,meta)
        destination=Path(destination)
        destination.mkdir(parents=True,exist_ok=False)
        profile=Profile(destination)
        profile.bind_environment(meta["scope"]["environment"])
        import torch
        training=dict(method="continual-dqn-v1",initial_state_sha256=meta["initial_state_sha256"],
                      torch_version=str(torch.__version__),pillow_version=pillow_version,
                      optimizer_sha256=ident,replay_manifest=meta,
                      holdout_evaluated=False,promotion=False)
        result=NeuralCheckpoints(profile,meta["scope"]["environment"]).save(trainer.policy,training)
        return dict(checkpoint=result,training=training,promotion=False,holdout_evaluated=False)
