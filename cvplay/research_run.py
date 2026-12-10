"""Serial, durable multi-seed CPU research experiments.

Bounded rolling native replay, whole-repetition recovery, no holdout
selection. All completed training and development reports reconstruct
before the first holdout environment is opened.
"""
from collections import deque
from contextlib import closing
from hashlib import sha256
import math
from pathlib import Path
import random
import shutil
import sqlite3
import tempfile
import time

from . import resources
from .actions import capabilities_for
from .active_experiment import ActiveCancelled, cancellation_point
from .active_run import _encode, _decode
from .advanced_dqn import AdvancedPolicy, Trainer, LEARNED
from .algorithms import create_algorithm
from .benchmarks import RandomBaseline
from .continual_dqn import _read_session, _runtime as replay_runtime
from .dqn import DQNTrainer, BATCH
from .dqn_resume import _runtime as optimizer_runtime
from .long_horizon import episode_windows, prioritized_sample
from .longitudinal import _complete, _summary
from .neural import validate_seed
from .neural_training import GAMES, state_digest
from .qualification_v2 import _run
from .replay import MAX_TRANSITIONS, MAX_BYTES
from .semantic_memory import ReadOnlySource, digest
from .storage import Profile, canonical
from .visual_robustness import GAMES_ALLOWED
from .workspace_storage import lease

ARMS=("candidate","plain","initial","random")
MAX_REPETITIONS=10
MAX_EVAL=50
MAX_REPORT_BYTES=2*1024*1024
MAX_META=16384
STATES=("created","running-training","failed-training","ready","running-holdout","failed-holdout","complete")


def scope(game,algorithm,checkpoints,steps,updates,repetitions,evaluation_episodes,seed):
    validate_seed(seed)
    if (type(game) is not str or game not in GAMES_ALLOWED
            or type(algorithm) is not str or algorithm not in LEARNED[1:]
            or type(checkpoints) not in (list,tuple) or not 1<=len(checkpoints)<=4
            or any(type(n) is not int or not 2<=n<=1024 for n in checkpoints)
            or any(a>=b for a,b in zip(checkpoints,checkpoints[1:]))
            or type(steps) is not int or not 1<=steps<=512
            or type(updates) is not int or not 1<=updates<=16
            or type(repetitions) is not int or not 1<=repetitions<=MAX_REPETITIONS
            or type(evaluation_episodes) is not int or not 4<=evaluation_episodes<=MAX_EVAL
            or seed+repetitions>10**9):
        raise ValueError("Invalid extended research budget")
    caps=capabilities_for(GAMES[game][0])
    if caps.extended or not caps.keys:
        raise ValueError("Extended research requires key-only capabilities")
    return dict(schema_version=1,game=game,algorithm=algorithm,checkpoints=list(checkpoints),
                steps=steps,updates=updates,repetitions=repetitions,evaluation_episodes=evaluation_episodes,
                seed=seed,device="cpu",capabilities=caps.describe(),
                runtime=dict(replay=replay_runtime(),optimizer=optimizer_runtime()),
                replay_limit=MAX_TRANSITIONS,replay_byte_limit=MAX_BYTES,
                collection="shared-random-rolling-whole-episode",arms=list(ARMS),
                max_training_actions=checkpoints[-1]*steps*repetitions,
                max_evaluation_actions=steps*evaluation_episodes*repetitions*len(checkpoints)*len(ARMS)*2,
                max_reconstruction_actions=(checkpoints[-1]+evaluation_episodes*len(checkpoints)*len(ARMS))*steps*repetitions,
                max_persisted_payload_bytes=repetitions*(2+3*len(checkpoints))*MAX_REPORT_BYTES,
                holdout_used_for_selection=False)


def _spec(value):
    keys=("game","algorithm","checkpoints","steps","updates","repetitions","evaluation_episodes","seed")
    if type(value) is not dict or not set(keys)<=value.keys() or value!=scope(*(value[k] for k in keys)):
        raise ValueError("Extended research scope or runtime differs")
    return value


def admission(spec,memory_mib=None):
    spec=_spec(spec)
    estimate=resources.plan(resources.discover(cuda=False),episodes=min(512,spec["checkpoints"][-1]),
                            workers=1,worker_mib=1024,memory_budget_mib=memory_mib,device="cpu")
    free=shutil.disk_usage(tempfile.gettempdir()).free//(1024**2)
    if free<512:
        raise ValueError("Insufficient research scratch space")
    return dict(estimate,scratch_free_mib=free,min_scratch_mib=512,hard_disk_limit=False)


def _seeds(spec,repetition,split):
    if type(repetition) is not int or not 0<=repetition<spec["repetitions"]:
        raise ValueError("Invalid research repetition")
    base={"train":140000,"development":100140000,"holdout":200140000}[split]+repetition*2048
    count=spec["checkpoints"][-1] if split=="train" else spec["evaluation_episodes"]
    return range(base,base+count)


def _evaluate(spec,repetition,policies,split,*,cancelled=None):
    factory,goal=GAMES[spec["game"]]
    caps=capabilities_for(factory)
    if (split not in ("development","holdout") or caps.describe()!=spec["capabilities"]
            or set(policies)!=set(ARMS)-{"random"} or any(p.keys!=caps.keys for p in policies.values())):
        raise ValueError("Invalid frozen research evaluation scope")
    before={a:state_digest(p) for a,p in policies.items()}
    rows={a:[] for a in ARMS}
    for i,seed in enumerate(_seeds(spec,repetition,split)):
        cancellation_point(cancelled)
        with tempfile.TemporaryDirectory(prefix="cv-play-research-eval-") as directory:
            for a in ARMS[i%len(ARMS):]+ARMS[:i%len(ARMS)]:
                cancellation_point(cancelled)
                row,_,audit=_run(factory,goal,Profile(Path(directory)/a),seed,spec["steps"],
                                 model=RandomBaseline(seed) if a=="random" else policies[a])
                if not _complete(row,spec["steps"]):
                    raise ValueError("Incomplete extended research evaluation")
                rows[a].append(dict(seed=seed,reward=row["reward"],terminal=row["terminal"],
                                    steps=row["steps"],initial_frame=row["initial_frame"],
                                    trace_sha256=digest([list(x[1:]) for x in audit])))
            if len({r[-1]["initial_frame"] for r in rows.values()})!=1:
                raise ValueError("Paired research initial frames differ")
    if before!={a:state_digest(p) for a,p in policies.items()}:
        raise ValueError("Frozen research policy changed")
    return dict(results=rows,summary={a:_summary(v) for a,v in rows.items()})


def _build(spec,repetition,*,cancelled=None,progress=None):
    factory,goal=GAMES[spec["game"]]
    caps=capabilities_for(factory)
    seed=spec["seed"]+repetition
    plain=create_algorithm("neural-v1",keys=caps.keys,seed=seed,device="cpu")
    initial=create_algorithm("neural-v1",keys=caps.keys,seed=seed,device="cpu")
    candidate=AdvancedPolicy(caps.keys,seed,spec["algorithm"])
    trainers={"plain":DQNTrainer(plain),"candidate":Trainer(candidate)}
    replay=deque()
    replay_count=replay_bytes=collected=collected_bytes=0
    history=sha256()
    rng=random.Random(seed)
    priority_rng=random.Random(seed)
    stages,frozen=[],[]
    train_frames=set()
    controls=None
    horizon=3 if spec["algorithm"] in ("multistep","prioritized","noisy") else 1
    for index,episode_seed in enumerate(_seeds(spec,repetition,"train"),1):
        cancellation_point(cancelled)
        if progress is not None:
            progress(repetition=repetition+1,episode=index,total_episodes=spec["checkpoints"][-1])
        with tempfile.TemporaryDirectory(prefix="cv-play-research-train-") as directory:
            profile=Profile(Path(directory)/"source")
            profile.bind_environment(spec["game"])
            row,batch,_=_run(factory,goal,profile,episode_seed,spec["steps"],
                             model=RandomBaseline(episode_seed),learn=True,transitions=True)
            if not _complete(row,spec["steps"]) or len(batch)!=row["steps"]:
                raise ValueError("Incomplete extended native collection")
            actual,_,verified=_read_session(ReadOnlySource(profile.root),batch[0].session)
            if actual["environment"]!=spec["game"] or batch!=verified:
                raise ValueError("Extended native replay differs")
        size=sum(len(t.before)+len(t.after) for t in batch)
        if size>MAX_BYTES or len(batch)>MAX_TRANSITIONS:
            raise ValueError("One research episode exceeds replay budget")
        while replay and (replay_count+len(batch)>MAX_TRANSITIONS or replay_bytes+size>MAX_BYTES):
            old,old_size,_=replay.popleft()
            replay_count-=len(old)
            replay_bytes-=old_size
        replay.append((batch,size,episode_windows(batch,horizon=horizon)))
        replay_count+=len(batch)
        replay_bytes+=size
        collected+=len(batch)
        collected_bytes+=size
        train_frames.add(row["initial_frame"])
        history.update(canonical(dict(row,trajectory=[{k:v for k,v in t.describe().items() if k!="session"}
                                                     for t in batch])).encode()+b"\n")
        rows=[t for episode,_,_ in replay for t in episode]
        windows=tuple(w for _,_,group in replay for w in group)
        if len(rows)!=replay_count or len(windows)!=len(rows):
            raise ValueError("Research replay window accounting differs")
        for _ in range(spec["updates"]):
            cancellation_point(cancelled)
            ids=[rng.randrange(len(rows)) for _ in range(BATCH)]
            trainers["plain"].update([rows[i] for i in ids])
            weighted=(prioritized_sample(windows,priority_rng,BATCH)
                      if spec["algorithm"] in ("prioritized","noisy") else [(windows[i],1.) for i in ids])
            trainers["candidate"].update(weighted)
        if index not in spec["checkpoints"]:
            continue
        policies={}
        for arm,p in (("candidate",candidate),("plain",plain),("initial",initial)):
            copy=(AdvancedPolicy(caps.keys,seed,spec["algorithm"]) if arm=="candidate"
                  else create_algorithm("neural-v1",keys=caps.keys,seed=seed,device="cpu"))
            copy.restore_state(p.export_state())
            copy.network.requires_grad_(False).eval()
            policies[arm]=copy
        expected=index*spec["updates"]
        if any(t.updates!=expected for t in trainers.values()):
            raise ValueError("Research optimizer budgets differ")
        development=_evaluate(spec,repetition,policies,"development",cancelled=cancelled)
        current={a:development["results"][a] for a in ("initial","random")}
        if controls is not None and controls!=current:
            raise ValueError("Research development controls differ")
        controls=current
        stages.append(dict(episode=index,optimizer_steps=expected,sampled_windows=expected*BATCH,
                           candidate_native_window_steps=trainers["candidate"].native_window_steps,
                           candidate_clipped_mass=trainers["candidate"].clipped_mass,
                           collected_actions=collected,collected_bytes=collected_bytes,
                           replay_transitions=replay_count,replay_bytes=replay_bytes,
                           history_sha256=history.hexdigest(),
                           policy_sha256={a:state_digest(p) for a,p in policies.items()},
                           development=development))
        frozen.append(policies)
    return dict(repetition=repetition,training_seed=seed,stages=stages,
                initial_frames=sorted(train_frames),promotion=False),frozen


def aggregate(reports):
    """Paired differences across independent training repetitions, not episodes."""
    output=[]
    for i in range(len(reports[0]["stages"])):
        deltas=[r["stages"][i]["holdout"]["summary"]["candidate"]["mean_reward"]-
                r["stages"][i]["holdout"]["summary"]["plain"]["mean_reward"] for r in reports]
        mean=sum(deltas)/len(deltas)
        se=(math.sqrt(sum((x-mean)**2 for x in deltas)/(len(deltas)-1))/math.sqrt(len(deltas))
            if len(deltas)>1 else None)
        output.append(dict(episode=reports[0]["stages"][i]["episode"],repetitions=len(deltas),
                           paired_return_deltas=deltas,mean_delta=mean,standard_error=se,
                           interval=None if se is None else [mean-1.96*se,mean+1.96*se],
                           interval_method="normal-approximation-descriptive" if se is not None else None))
    return output


class ResearchRun:
    def __init__(self,root):
        self.root=Path(root)
        self.path=self.root/"research.sqlite3"

    def connect(self,write=False):
        if self.root.is_symlink() or self.path.is_symlink() or not self.path.is_file():
            raise ValueError("Expected existing dedicated research run")
        db=sqlite3.connect(self.path.resolve().as_uri()+("?mode=rw" if write else "?mode=ro"),uri=True,timeout=10)
        if not write:
            db.execute("PRAGMA query_only=ON")
        return db

    @classmethod
    def create(cls,root,**kwargs):
        spec=scope(**kwargs)
        run=cls(root)
        run.root.mkdir(parents=True,exist_ok=False)
        raw,check=_encode(spec,MAX_META)
        with closing(sqlite3.connect(run.path)) as db,db:
            db.execute("CREATE TABLE run (id INTEGER PRIMARY KEY CHECK(id=1),spec TEXT,checksum TEXT,state TEXT)")
            db.execute("CREATE TABLE reports (repetition INTEGER PRIMARY KEY,report TEXT,checksum TEXT,seconds REAL)")
            db.execute("CREATE TABLE weights (repetition INTEGER,episode INTEGER,arm TEXT,payload TEXT,checksum TEXT,PRIMARY KEY(repetition,episode,arm))")
            db.execute("CREATE TABLE holdout (repetition INTEGER PRIMARY KEY,report TEXT,checksum TEXT)")
            db.execute("INSERT INTO run VALUES (1,?,?,'created')",(raw,check))
        return run

    def _read(self,db):
        meta=db.execute("SELECT CASE WHEN length(CAST(spec AS BLOB))<=? THEN spec END,checksum,CASE WHEN length(state)<=32 THEN state END FROM run WHERE id=1",(MAX_META,)).fetchone()
        if not meta or meta[2] not in STATES:
            raise ValueError("Invalid research state")
        spec=_spec(_decode(meta[0],meta[1],MAX_META))
        state=meta[2]
        ids=[r[0] for r in db.execute("SELECT repetition FROM reports ORDER BY repetition LIMIT 11")]
        held=[r[0] for r in db.execute("SELECT repetition FROM holdout ORDER BY repetition LIMIT 11")]
        if (ids!=list(range(len(ids))) or len(ids)>spec["repetitions"]
                or (len(ids)==spec["repetitions"])!=(state in ("ready","running-holdout","failed-holdout","complete"))
                or held!=(ids if state=="complete" else [])):
            raise ValueError("Research repetition boundaries differ")
        expected={(i,e,a) for i in ids for e in spec["checkpoints"] for a in ARMS if a!="random"}
        if db.execute("SELECT COUNT(*) FROM weights").fetchone()[0]!=len(expected):
            raise ValueError("Research checkpoint boundaries differ")
        actual=set(db.execute("SELECT repetition,episode,CASE WHEN length(arm)<=16 THEN arm END FROM weights"))
        if actual!=expected:
            raise ValueError("Research checkpoint identities differ")
        return spec,state,ids

    def overview(self):
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            spec,state,ids=self._read(db)
        return dict(state=state,completed=len(ids),total=spec["repetitions"],game=spec["game"],algorithm=spec["algorithm"])

    def _reports(self,db,table,ids,spec):
        if table not in ("reports","holdout"):
            raise ValueError("Invalid research report table")
        rows=db.execute(f"SELECT repetition,CASE WHEN length(CAST(report AS BLOB))<=? THEN report END,checksum FROM {table} ORDER BY repetition LIMIT 11",(MAX_REPORT_BYTES,)).fetchall()
        if [r[0] for r in rows]!=ids:
            raise ValueError("Research reports missing")
        reports=[_decode(raw,check,MAX_REPORT_BYTES) for _,raw,check in rows]
        if any(type(r) is not dict or r.get("repetition")!=i or type(r.get("stages")) is not list
               or len(r["stages"])!=len(spec["checkpoints"])
               or any(type(s) is not dict or s.get("episode")!=e for s,e in zip(r["stages"],spec["checkpoints"]))
               for i,r in zip(ids,reports)):
            raise ValueError("Research report boundaries differ")
        return reports

    def status(self):
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            spec,state,ids=self._read(db)
            reports=self._reports(db,"reports",ids,spec)
            times=[r[0] for r in db.execute("SELECT seconds FROM reports ORDER BY repetition")]
            if any(type(s) not in (int,float) or not math.isfinite(s) or s<0 for s in times):
                raise ValueError("Invalid research duration")
            holdout=self._reports(db,"holdout",ids,spec) if state=="complete" else None
        return dict(spec=spec,state=state,completed=len(ids),total=spec["repetitions"],
                    training=reports,seconds=times,holdout=holdout,
                    aggregate=aggregate(holdout) if holdout else None,
                    holdout_evaluated=state=="complete",promotion=False,
                    recovery_boundary="completed-repetition")

    def advance(self,*,holdout=False,memory_mib=None,cancelled=None,progress=None):
        if (type(holdout) is not bool or holdout and cancelled is not None
                or any(fn is not None and not callable(fn) for fn in (cancelled,progress))):
            raise ValueError("Invalid research phase request")
        with lease(self.root):
            current=self.status()
            expected="ready" if holdout else "created"
            if current["state"]!=expected:
                raise ValueError("Research phase unavailable")
            spec=current["spec"]
            allocation=admission(spec,memory_mib)
            # Admission is a conservative estimate, not a reservation/quota.
            required=spec["max_persisted_payload_bytes"]+512*1024**2
            if shutil.disk_usage(self.root).free<required:
                raise ValueError("Insufficient research checkpoint disk space")
            allocation=dict(allocation,workspace_required_bytes=required)
            if cancelled is not None and cancelled():
                return dict(current,cancelled=True,allocation=allocation)
            claim="running-holdout" if holdout else "running-training"
            with closing(self.connect(True)) as db,db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute("UPDATE run SET state=? WHERE id=1 AND state=?",(claim,expected)).rowcount!=1:
                    raise RuntimeError("Research claim lost")
            try:
                if holdout:
                    snapshots=[]
                    for index,stored in enumerate(current["training"]):
                        report,policies=_build(spec,index)
                        if canonical(report)!=canonical(stored):
                            raise ValueError("Research training/development reconstruction differs")
                        with closing(self.connect()) as db:
                            for stage,group in zip(report["stages"],policies):
                                for arm,p in group.items():
                                    weight=db.execute("SELECT CASE WHEN length(CAST(payload AS BLOB))<=? THEN payload END,checksum FROM weights WHERE repetition=? AND episode=? AND arm=?",
                                                      (MAX_REPORT_BYTES,index,stage["episode"],arm)).fetchone()
                                    if not weight or _decode(*weight,MAX_REPORT_BYTES)!=p.export_state():
                                        raise ValueError("Research numeric checkpoint differs")
                        snapshots.append(policies)
                    held=[]
                    for index,(stored,groups) in enumerate(zip(current["training"],snapshots)):
                        stages=[]
                        controls=None
                        for stage,policies in zip(stored["stages"],groups):
                            result=_evaluate(spec,index,policies,"holdout")
                            actual_controls={a:result["results"][a] for a in ("initial","random")}
                            if controls is not None and controls!=actual_controls:
                                raise ValueError("Research holdout controls differ")
                            controls=actual_controls
                            frames={r["initial_frame"] for r in result["results"]["random"]}
                            development={r["initial_frame"] for r in stage["development"]["results"]["random"]}
                            stages.append(dict(episode=stage["episode"],holdout=result,
                                               train_overlap=len(frames&set(stored["initial_frames"])),
                                               development_overlap=len(frames&development)))
                        held.append(dict(repetition=index,stages=stages))
                    with closing(self.connect(True)) as db,db:
                        db.execute("BEGIN IMMEDIATE")
                        for index,report in enumerate(held):
                            raw,check=_encode(report,MAX_REPORT_BYTES)
                            db.execute("INSERT INTO holdout VALUES (?,?,?)",(index,raw,check))
                        if db.execute("UPDATE run SET state='complete' WHERE id=1 AND state=?",(claim,)).rowcount!=1:
                            raise RuntimeError("Research claim lost")
                else:
                    index=current["completed"]
                    started=time.monotonic()
                    report,policies=_build(spec,index,cancelled=cancelled,progress=progress)
                    cancellation_point(cancelled)
                    raw,check=_encode(report,MAX_REPORT_BYTES)
                    with closing(self.connect(True)) as db,db:
                        db.execute("BEGIN IMMEDIATE")
                        cancellation_point(cancelled)
                        db.execute("INSERT INTO reports VALUES (?,?,?,?)",(index,raw,check,time.monotonic()-started))
                        for stage,group in zip(report["stages"],policies):
                            for arm,p in group.items():
                                data,dig=_encode(p.export_state(),MAX_REPORT_BYTES)
                                db.execute("INSERT INTO weights VALUES (?,?,?,?,?)",(index,stage["episode"],arm,data,dig))
                        next_state="ready" if index+1==spec["repetitions"] else "created"
                        if db.execute("UPDATE run SET state=? WHERE id=1 AND state=?",(next_state,claim)).rowcount!=1:
                            raise RuntimeError("Research claim lost")
            except BaseException as exc:
                next_state=("created" if isinstance(exc,ActiveCancelled) and not holdout else
                            "failed-holdout" if holdout else "failed-training")
                with closing(self.connect(True)) as db,db:
                    db.execute("UPDATE run SET state=? WHERE id=1 AND state=?",(next_state,claim))
                if next_state=="created":
                    return dict(self.status(),cancelled=True,allocation=allocation)
                raise
            return dict(self.status(),cancelled=False,allocation=allocation)

    def recover(self):
        with lease(self.root),closing(self.connect(True)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            _,state,_=self._read(db)
            if state not in ("running-training","failed-training"):
                raise ValueError("Only interrupted research training can recover")
            db.execute("UPDATE run SET state='created' WHERE id=1")
        return self.status()
