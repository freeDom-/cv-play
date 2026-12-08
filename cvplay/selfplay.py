"""Two-role visual self-play with frozen opponents and independent promotion gates."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import random
import re
import sqlite3
import time

import torch
from PIL import __version__ as pillow_version

from .actor_critic import ActorCriticTrainer,SamplingActor
from .algorithms import create_algorithm
from .benchmark_games import SPLIT_SEEDS
from .core import Action,Decision,Outcome
from .neural import validate_seed,resolve_device
from .neural_training import NeuralCheckpoints,ReadOnlyNeuralProfile,state_digest,game_scope
from .selfplay_game import TakeawayDuel,GAME,MAX_PLIES
from .storage import Profile,Recording,canonical
from .replay import _read,_frame,MAX_LOG_BYTES

CAPS=TakeawayDuel.action_capabilities
GOAL="Win the visual two-player game"
MAX_GENERATIONS=4
MAX_MATCHES=256
ROLLOUTS=4
DIGEST=re.compile(r"[a-f0-9]{64}")
SESSION=re.compile(r"[a-f0-9]{32}")


class RandomDuelPolicy:
    def __init__(self,seed):
        self.rng=random.Random(seed)

    def decide(self,obs,allowed_keys,history,goal):
        if tuple(allowed_keys)!=CAPS.keys:
            raise ValueError("Duel baseline scope differs")
        return Decision(Action(self.rng.choice(allowed_keys)))


def play_match(root,candidate,opponent,*,seed,role,sampler=None,opponent_id=None,generation=None,parent=None):
    """Dedicated offline broker. Native terminal result credits the last own action.

    Each policy sees only its own rendered observation, the authorized keys,
    empty history and a generic goal. The opponent is never trained here.
    """
    if type(role) is not int or role not in (0,1):
        raise ValueError("Invalid candidate role")
    if sampler is not None and sampler.policy is not candidate:
        raise ValueError("Invalid candidate sampler")
    if sampler is not None and seed not in SPLIT_SEEDS["train"]:
        raise ValueError("Self-play training must use reserved train seeds")
    if sampler is not None and (type(generation) is not int or not 1<=generation<=MAX_GENERATIONS or
            any(not isinstance(v,str) or not DIGEST.fullmatch(v) for v in (parent,opponent_id))):
        raise ValueError("Invalid training generation binding")
    if sampler is None and (generation is not None or parent is not None):
        raise ValueError("Evaluation cannot carry training generation binding")
    env=TakeawayDuel()
    rec=None
    pending=None
    try:
        env.reset(seed)
        rec=Recording(Path(root))
        initial_observations=[env.observe(r) for r in (0,1)]
        initial=[obs.digest for obs in initial_observations]
        for obs in initial_observations:
            rec.frame(obs)
        rec.event("configuration",mode="selfplay-train" if sampler else "selfplay-evaluate",
                  seed=seed,candidate_role=role,opponent=opponent_id,generation=generation,parent=parent,capabilities=CAPS.describe(),
                  initial_frames=initial)
        winner=None
        moves=[]
        for ply in range(MAX_PLIES):
            active=ply%2
            obs=env.observe(active)
            model=(sampler or candidate) if active==role else opponent
            decision=model.decide(obs,CAPS.keys,[],GOAL)
            if not isinstance(decision,Decision) or decision.action is None:
                raise ValueError("Duel requires an authorized action")
            CAPS.authorize(decision.action)
            fresh=env.observe(active)
            if fresh.digest!=obs.digest or time.monotonic()-fresh.captured_at>5:
                raise RuntimeError("Duel observation changed or is stale")
            rec.event("action_request",ply=ply,role=active,key=decision.action.key,
                      before=rec.frame(fresh),before_hash=fresh.digest)
            winner=env.act(active,decision.action)
            moves.append(dict(role=active,key=decision.action.key))
            rec.event("action_result",ply=ply,role=active,terminal=winner is not None,
                      winner=winner,after=rec.frame(env.observe(active)),reward_source="native")
            if sampler is not None:
                if active==role:
                    pending=(obs,decision.action)
                if pending is not None and (active!=role or winner is not None):
                    score=(1 if winner==role else -1) if winner is not None else 0
                    sampler.observe_outcome(*pending,Outcome(score,winner is not None),"native")
                    pending=None
            if winner is not None:
                break
        if winner not in (0,1):
            raise RuntimeError("Duel did not reach a native terminal result")
        score=1 if winner==role else -1
        if sampler is not None and (pending is not None or not sampler.trials or
                not sampler.trials[-1].terminal or sum(t.reward for t in sampler.trials)!=score or
                [candidate.actions[t.action].key for t in sampler.trials]!=[m["key"] for m in moves if m["role"]==role]):
            raise ValueError("Self-play trajectory differs from recorded match")
        rec.event("match_end",winner=winner,candidate_reward=score,plies=len(moves),terminal=True,reward_source="native")
        return dict(session=rec.id,seed=seed,role=role,winner=winner,reward=score,plies=len(moves),
                    initial_frame=initial[role],opponent=opponent_id,generation=generation,parent=parent)
    except BaseException as exc:
        if rec is not None:
            try:
                rec.event("session_error",error_type=type(exc).__name__)
            except Exception:
                pass
        raise
    finally:
        env.close()


def _summary(rows,seeds):
    if not isinstance(rows,list) or len(rows)!=2*len(seeds):
        raise ValueError("Incomplete role-balanced tournament")
    expected=[(seed,role) for seed in seeds for role in (0,1)]
    for row,(seed,role) in zip(rows,expected):
        if (not isinstance(row,dict) or row.get("seed")!=seed or type(row.get("role")) is not int or row["role"]!=role
                or type(row.get("winner")) is not int or row["winner"] not in (0,1)
                or type(row.get("reward")) is not int or row["reward"]!=(1 if row["winner"]==role else -1)
                or type(row.get("plies")) is not int or not 1<=row["plies"]<=MAX_PLIES
                or not isinstance(row.get("initial_frame"),str) or not DIGEST.fullmatch(row["initial_frame"])):
            raise ValueError("Invalid native tournament row")
    return dict(matches=len(rows),wins=sum(r["reward"]==1 for r in rows),
                losses=sum(r["reward"]==-1 for r in rows),score=sum(r["reward"] for r in rows)/len(rows),
                first_score=sum(r["reward"] for r in rows if r["role"]==0)/len(seeds),
                second_score=sum(r["reward"] for r in rows if r["role"]==1)/len(seeds))


def tournament(candidate,opponent,*,split,random_opponent=False):
    if split not in ("development","holdout"):
        raise ValueError("Invalid self-play evaluation split")
    seeds=SPLIT_SEEDS[split]
    rows=[]
    with TemporaryDirectory(prefix="cv-play-selfplay-") as root:
        for seed in seeds:
            for role in (0,1):
                rival=RandomDuelPolicy(seed+1) if random_opponent else opponent
                row=play_match(root,candidate,rival,seed=seed,role=role)
                del row["session"]
                rows.append(row)
    return dict(split=split,results=rows,summary=_summary(rows,seeds))


def promotion_gate(report):
    """Only paired development results may select a new champion."""
    if not isinstance(report,dict) or set(report)!={"head_to_head","candidate_random","champion_random"}:
        raise ValueError("Invalid self-play promotion report")
    summaries={}
    for name,value in report.items():
        if not isinstance(value,dict) or value.get("split")!="development":
            raise ValueError("Only development tournaments may promote")
        summary=_summary(value.get("results"),SPLIT_SEEDS["development"])
        if value.get("summary")!=summary:
            raise ValueError("Self-play tournament metrics differ")
        summaries[name]=summary
    for a,b,c in zip(report["head_to_head"]["results"],report["candidate_random"]["results"],report["champion_random"]["results"]):
        if len({a["initial_frame"],b["initial_frame"],c["initial_frame"]})!=1:
            raise ValueError("Self-play benchmark initial frames differ")
    return summaries["head_to_head"]["score"]>0 and summaries["candidate_random"]["score"]>=summaries["champion_random"]["score"]


def validate_training_audit(profile,training,generation,parent,pool):
    if (not isinstance(training,dict) or training.get("method")!="selfplay-v1" or
            type(training.get("generation")) is not int or training["generation"]!=generation or
            training.get("parent")!=parent or training.get("opponents")!=pool or
            training.get("training_seeds")!=list(SPLIT_SEEDS["train"])):
        raise ValueError("Self-play checkpoint training scope differs")
    rows=training.get("matches")
    if (not isinstance(rows,list) or not 16<=len(rows)<=MAX_MATCHES or len(rows)%2 or
            training.get("updates")!=(len(rows)+ROLLOUTS-1)//ROLLOUTS):
        raise ValueError("Invalid self-play training match budget")
    sessions=set()
    seeds=SPLIT_SEEDS["train"]
    for index,row in enumerate(rows):
        seed=seeds[(index//2)%len(seeds)]
        role=index%2
        rival=pool[(index//(2*len(seeds)))%len(pool)]
        if (not isinstance(row,dict) or row.get("seed")!=seed or type(row.get("role")) is not int or row["role"]!=role
                or row.get("opponent")!=rival or row.get("generation")!=generation or row.get("parent")!=parent or type(row.get("winner")) is not int or row["winner"] not in (0,1)
                or type(row.get("reward")) is not int or row["reward"]!=(1 if row["winner"]==role else -1)
                or type(row.get("plies")) is not int or not 1<=row["plies"]<=MAX_PLIES):
            raise ValueError("Invalid self-play match audit")
        session=row.get("session")
        if not isinstance(session,str) or not SESSION.fullmatch(session) or session in sessions:
            raise ValueError("Invalid or duplicate self-play session")
        sessions.add(session)
        path=profile.root/"sessions"/session
        events=[json.loads(line) for line in _read(path/"events.jsonl",MAX_LOG_BYTES).splitlines()]
        if not events or any(not isinstance(e,dict) for e in events) or any(e.get("event")=="session_error" for e in events):
            raise ValueError("Invalid self-play recording")
        config=[e for e in events if e.get("event")=="configuration"]
        if len(config)!=1:
            raise ValueError("Invalid self-play recording configuration")
        cfg=config[0]
        initial=cfg.get("initial_frames")
        if (cfg.get("mode")!="selfplay-train" or cfg.get("seed")!=seed or cfg.get("candidate_role")!=role or
                cfg.get("opponent")!=rival or cfg.get("generation")!=generation or cfg.get("parent")!=parent or cfg.get("capabilities")!=CAPS.describe() or
                not isinstance(initial,list) or len(initial)!=2 or initial[role]!=row.get("initial_frame")):
            raise ValueError("Self-play recording scope differs")
        for digest in initial:
            if not isinstance(digest,str) or not DIGEST.fullmatch(digest):
                raise ValueError("Invalid duel initial frame")
            _frame(path,digest+".png",digest)
        end=events[-1]
        if (end.get("event")!="match_end" or end.get("terminal") is not True or end.get("reward_source")!="native" or
                end.get("winner")!=row["winner"] or end.get("candidate_reward")!=row["reward"] or end.get("plies")!=row["plies"]):
            raise ValueError("Self-play terminal result differs")
        acts=[e for e in events if e.get("event") in ("action_request","action_result")]
        if len(acts)!=2*row["plies"]:
            raise ValueError("Incomplete self-play action audit")
        for ply in range(row["plies"]):
            request,outcome=acts[2*ply:2*ply+2]
            terminal=ply==row["plies"]-1
            if (request.get("event")!="action_request" or outcome.get("event")!="action_result" or
                    request.get("ply")!=ply or outcome.get("ply")!=ply or
                    request.get("role")!=ply%2 or outcome.get("role")!=ply%2 or
                    outcome.get("terminal") is not terminal or outcome.get("reward_source")!="native" or
                    outcome.get("winner")!=(row["winner"] if terminal else None)):
                raise ValueError("Invalid self-play action audit")
            CAPS.authorize(Action(request.get("key")))
            _frame(path,request.get("before"),request.get("before_hash"))
            name=outcome.get("after")
            if not isinstance(name,str) or not name.endswith(".png"):
                raise ValueError("Invalid self-play result frame")
            _frame(path,name,name[:-4])


class SelfplayStore:
    def __init__(self,profile):
        game_scope(profile,GAME)
        self.profile=profile

    def connect(self,*,write=False):
        path=self.profile.root/"selfplay.sqlite3"
        if path.is_symlink():
            raise ValueError("Invalid self-play store path")
        if write:
            return sqlite3.connect(path,timeout=10)
        if not path.is_file():
            raise ValueError("No completed self-play generations")
        return sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=10)

    def initialize(self,ident):
        if not isinstance(ident,str) or not DIGEST.fullmatch(ident):
            raise ValueError("Invalid initial checkpoint")
        _,training=NeuralCheckpoints(self.profile,GAME).load(ident)
        if training.get("method")!="selfplay-initial":
            raise ValueError("Invalid initial self-play checkpoint")
        with closing(self.connect(write=True)) as db,db:
            db.execute("CREATE TABLE IF NOT EXISTS generations (generation INTEGER PRIMARY KEY,checkpoint TEXT NOT NULL UNIQUE,parent TEXT,promoted INTEGER NOT NULL,report TEXT)")
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT COUNT(*) FROM generations").fetchone()[0]:
                raise ValueError("Self-play store already initialized")
            db.execute("INSERT INTO generations VALUES (0,?,NULL,1,NULL)",(ident,))

    def commit(self,generation,ident,parent,*,device="cpu"):
        if (type(generation) is not int or not 1<=generation<=MAX_GENERATIONS or
                any(not isinstance(v,str) or not DIGEST.fullmatch(v) for v in (ident,parent))):
            raise ValueError("Invalid self-play generation")
        history=self.generations()
        pool=[row["checkpoint"] for row in history if row["promoted"]]
        if len(history)!=generation or pool[-1]!=parent:
            raise RuntimeError("Self-play champion or generation changed")
        checkpoints=NeuralCheckpoints(self.profile,GAME)
        candidate,training=checkpoints.load(ident,device=device)
        validate_training_audit(self.profile,training,generation,parent,pool)
        current,_=checkpoints.load(parent,device=device)
        before=(state_digest(candidate),state_digest(current))
        report=dict(head_to_head=tournament(candidate,current,split="development"),
                    candidate_random=tournament(candidate,None,split="development",random_opponent=True),
                    champion_random=tournament(current,None,split="development",random_opponent=True))
        if before!=(state_digest(candidate),state_digest(current)):
            raise RuntimeError("Frozen evaluation policy changed")
        promoted=promotion_gate(report)
        payload=canonical(dict(schema_version=1,generation=generation,checkpoint=ident,parent=parent,
                               runtime=dict(device=device,torch_version=str(torch.__version__),pillow_version=pillow_version),
                               report=report))
        if len(payload.encode())>1024*1024:
            raise ValueError("Self-play report exceeds budget")
        with closing(self.connect(write=True)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            current=db.execute("SELECT checkpoint FROM generations WHERE promoted=1 ORDER BY generation DESC LIMIT 1").fetchone()
            last=db.execute("SELECT MAX(generation) FROM generations").fetchone()[0]
            if current!=(parent,) or last!=generation-1:
                raise RuntimeError("Self-play champion or generation changed")
            db.execute("INSERT INTO generations VALUES (?,?,?,?,?)",(generation,ident,parent,int(promoted),payload))
        return promoted

    def generations(self):
        with closing(self.connect()) as db:
            rows=db.execute("SELECT generation,checkpoint,parent,promoted,CASE WHEN length(report)<=1048576 THEN report END FROM generations ORDER BY generation LIMIT ?",(MAX_GENERATIONS+2,)).fetchall()
        if not 1<=len(rows)<=MAX_GENERATIONS+1:
            raise ValueError("Invalid self-play generation count")
        result=[]
        champion=None
        for index,(generation,ident,parent,promoted,payload) in enumerate(rows):
            if (generation!=index or not isinstance(ident,str) or not DIGEST.fullmatch(ident) or
                    parent!=champion or promoted not in (0,1)):
                raise ValueError("Invalid self-play generation history")
            if index==0:
                if promoted!=1 or payload is not None:
                    raise ValueError("Invalid initial self-play generation")
                report=None
            else:
                if not isinstance(payload,str):
                    raise ValueError("Missing self-play promotion report")
                envelope=json.loads(payload)
                if (not isinstance(envelope,dict) or set(envelope)!={"schema_version","generation","checkpoint","parent","runtime","report"} or
                        envelope["schema_version"]!=1 or envelope["generation"]!=generation or envelope["checkpoint"]!=ident or
                        envelope["parent"]!=parent or canonical(envelope)!=payload):
                    raise ValueError("Self-play promotion identity differs")
                runtime=envelope["runtime"]
                if (not isinstance(runtime,dict) or set(runtime)!={"device","torch_version","pillow_version"} or
                        any(not isinstance(v,str) or not v for v in runtime.values())):
                    raise ValueError("Invalid self-play promotion runtime")
                report=envelope["report"]
                if bool(promoted)!=promotion_gate(report):
                    raise ValueError("Self-play promotion history differs")
            if promoted:
                champion=ident
            result.append(dict(generation=generation,checkpoint=ident,parent=parent,promoted=bool(promoted),report=report))
        return result


def train_selfplay(root,*,generations=2,matches=256,seed=0,device="cpu"):
    if (type(generations) is not int or not 1<=generations<=MAX_GENERATIONS or
            type(matches) is not int or not 16<=matches<=MAX_MATCHES or matches%2):
        raise ValueError("Invalid self-play generation or balanced match budget")
    validate_seed(seed)
    resolve_device(device)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    profile=Profile(root)
    profile.bind_environment(GAME)
    checkpoints=NeuralCheckpoints(profile,GAME)
    initial=create_algorithm("actor-critic-v1",capabilities=CAPS,seed=seed,device=device)
    initial_id=checkpoints.save(initial,dict(method="selfplay-initial",seed=seed))
    store=SelfplayStore(profile)
    store.initialize(initial_id)
    champion_id=initial_id
    pool=[initial_id]
    rng=random.Random(seed)
    seeds=SPLIT_SEEDS["train"]
    for generation in range(1,generations+1):
        candidate,_=checkpoints.load(champion_id,device=device)
        frozen={ident:checkpoints.load(ident,device=device)[0] for ident in pool}
        digests={ident:state_digest(p) for ident,p in frozen.items()}
        trainer=ActorCriticTrainer(candidate)
        trajectories=[]
        audit=[]
        for index in range(matches):
            match_seed=seeds[(index//2)%len(seeds)]
            role=index%2
            opponent_id=pool[(index//(2*len(seeds)))%len(pool)]
            sampler=SamplingActor(candidate,rng)
            row=play_match(root,candidate,frozen[opponent_id],seed=match_seed,role=role,
                           sampler=sampler,opponent_id=opponent_id,generation=generation,parent=champion_id)
            audit.append(row)
            trajectories.append(tuple(sampler.trials))
            if len(trajectories)==ROLLOUTS or index==matches-1:
                trainer.update(trajectories)
                trajectories.clear()
        if any(state_digest(p)!=digests[ident] for ident,p in frozen.items()):
            raise RuntimeError("Frozen self-play opponent changed")
        training=dict(method="selfplay-v1",generation=generation,parent=champion_id,opponents=list(pool),
                      seed=seed,device=device,torch_version=str(torch.__version__),pillow_version=pillow_version,
                      training_seeds=list(seeds),matches=audit,updates=trainer.updates)
        ident=checkpoints.save(candidate,training)
        if store.commit(generation,ident,champion_id,device=device):
            champion_id=ident
            pool.append(ident)
    return dict(initial=initial_id,champion=champion_id,generations=store.generations(),
                holdout_evaluated=False,public_splits=True)


def evaluate_selfplay(root,*,split="holdout",device="cpu"):
    if split not in ("development","holdout"):
        raise ValueError("Invalid self-play evaluation split")
    profile=ReadOnlyNeuralProfile(root)
    checkpoints=NeuralCheckpoints(profile,GAME)
    rows=SelfplayStore(profile).generations()
    initial_id=rows[0]["checkpoint"]
    champion_id=next(r["checkpoint"] for r in reversed(rows) if r["promoted"])
    initial,initial_training=checkpoints.load(initial_id,device=device)
    if initial_training.get("method")!="selfplay-initial":
        raise ValueError("Invalid initial self-play checkpoint")
    pool=[initial_id]
    for row in rows[1:]:
        _,training=checkpoints.load(row["checkpoint"],device=device)
        validate_training_audit(profile,training,row["generation"],row["parent"],pool)
        if row["promoted"]:
            pool.append(row["checkpoint"])
    champion,_=checkpoints.load(champion_id,device=device)
    report=dict(head_to_head=tournament(champion,initial,split=split),
                champion_random=tournament(champion,None,split=split,random_opponent=True),
                initial_random=tournament(initial,None,split=split,random_opponent=True))
    return dict(schema_version=1,initial=initial_id,champion=champion_id,split=split,report=report,
                generations=len(rows)-1,promotion=False,recordings_retained=False,public_splits=True)
