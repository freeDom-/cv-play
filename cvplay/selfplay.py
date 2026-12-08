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
from .neural_training import NeuralCheckpoints,ReadOnlyNeuralProfile,state_digest
from .selfplay_game import TakeawayDuel,GAME,MAX_PLIES
from .storage import Profile,Recording,canonical

CAPS=TakeawayDuel.action_capabilities
GOAL="Win the visual two-player game"
MAX_GENERATIONS=4
MAX_MATCHES=256
ROLLOUTS=4
DIGEST=re.compile(r"[a-f0-9]{64}")


class RandomDuelPolicy:
    def __init__(self,seed):
        self.rng=random.Random(seed)

    def decide(self,obs,allowed_keys,history,goal):
        if tuple(allowed_keys)!=CAPS.keys:
            raise ValueError("Duel baseline scope differs")
        return Decision(Action(self.rng.choice(allowed_keys)))


def play_match(root,candidate,opponent,*,seed,role,sampler=None,opponent_id=None):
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
    env=TakeawayDuel()
    rec=None
    pending=None
    try:
        env.reset(seed)
        rec=Recording(Path(root))
        initial=[env.observe(r).digest for r in (0,1)]
        rec.event("configuration",mode="selfplay-train" if sampler else "selfplay-evaluate",
                  seed=seed,candidate_role=role,opponent=opponent_id,capabilities=CAPS.describe(),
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
                    initial_frame=initial[role],opponent=opponent_id)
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
                or row.get("reward")!=(1 if row["winner"]==role else -1)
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


class SelfplayStore:
    def __init__(self,profile):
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
        with closing(self.connect(write=True)) as db,db:
            db.execute("CREATE TABLE IF NOT EXISTS generations (generation INTEGER PRIMARY KEY,checkpoint TEXT NOT NULL UNIQUE,parent TEXT,promoted INTEGER NOT NULL,report TEXT)")
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT COUNT(*) FROM generations").fetchone()[0]:
                raise ValueError("Self-play store already initialized")
            db.execute("INSERT INTO generations VALUES (0,?,NULL,1,NULL)",(ident,))

    def commit(self,generation,ident,parent,report):
        if (type(generation) is not int or not 1<=generation<=MAX_GENERATIONS or
                any(not isinstance(v,str) or not DIGEST.fullmatch(v) for v in (ident,parent))):
            raise ValueError("Invalid self-play generation")
        promoted=promotion_gate(report)
        payload=canonical(report)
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
                report=json.loads(payload)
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
                           sampler=sampler,opponent_id=opponent_id)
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
        current=frozen[champion_id]
        report=dict(head_to_head=tournament(candidate,current,split="development"),
                    candidate_random=tournament(candidate,None,split="development",random_opponent=True),
                    champion_random=tournament(current,None,split="development",random_opponent=True))
        if store.commit(generation,ident,champion_id,report):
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
    initial,_=checkpoints.load(initial_id,device=device)
    champion,_=checkpoints.load(champion_id,device=device)
    report=dict(head_to_head=tournament(champion,initial,split=split),
                champion_random=tournament(champion,None,split=split,random_opponent=True),
                initial_random=tournament(initial,None,split=split,random_opponent=True))
    return dict(schema_version=1,initial=initial_id,champion=champion_id,split=split,report=report,
                generations=len(rows)-1,promotion=False,recordings_retained=False,public_splits=True)
