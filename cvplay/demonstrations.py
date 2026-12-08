"""Recorded offline demonstrations with explicit provenance and session splits."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import json
import re
import sqlite3

from .actions import ExtendedAction,action_dict
from .actor_benchmark import MAX_STEPS as ACTOR_STEPS
from .benchmark_games import SPLIT_SEEDS
from .core import Action,Decision
from .engine import run_episode
from .neural_training import GAMES,NeuralCheckpoints,ReadOnlyNeuralProfile,game_scope,new_policy
from .replay import _action,_frame,_read,MAX_LOG_BYTES
from .storage import canonical

GAMES_ALLOWED={"neural-chain":2,"actor-challenge":ACTOR_STEPS}
MAX_SESSIONS=128
MAX_EXAMPLES=MAX_SESSIONS*ACTOR_STEPS
MAX_DATA_BYTES=32*1024*1024
SESSION=re.compile(r"[a-f0-9]{32}")
DIGEST=re.compile(r"[a-f0-9]{64}")


def split_seed(split,seed):
    if split not in ("train","development") or type(seed) is not int or seed not in SPLIT_SEEDS[split]:
        raise ValueError("Demonstrations require a reserved training or development seed")


class OperatorSequence:
    def __init__(self,actions,caps):
        self.actions=tuple(actions)
        self.caps=caps
        self.index=0

    def decide_action(self,obs,caps,history,goal):
        if caps!=self.caps:
            raise ValueError("Operator demonstration capability scope changed")
        if self.index>=len(self.actions):
            return Decision(None)
        action=self.actions[self.index]
        self.index+=1
        return Decision(action,"Explicit operator demonstration")

    def decide(self,obs,allowed_keys,history,goal):
        if tuple(allowed_keys)!=self.caps.keys or self.caps.extended:
            raise ValueError("Operator demonstration scope changed")
        return self.decide_action(obs,self.caps,history,goal)


def parse_actions(raw,policy,max_steps):
    if not isinstance(raw,list) or not 1<=len(raw)<=max_steps:
        raise ValueError("Operator demonstration must contain a bounded action sequence")
    result=[]
    for item in raw:
        if isinstance(item,str):
            action=Action(item)
        elif isinstance(item,dict) and set(item)=={"kind","key"} and item["kind"]=="tap":
            action=Action(item["key"])
        else:
            action=ExtendedAction.parse(item)
        if hasattr(policy,"capabilities"):
            policy.capabilities.authorize(action)
            if action not in policy.actions:
                raise ValueError("Operator action outside versioned policy catalog")
        elif not isinstance(action,Action) or action.key not in policy.keys:
            raise ValueError("Operator action outside key policy scope")
        result.append(action)
    return result


def _label(policy,key):
    if hasattr(policy,"actions"):
        keys=tuple(a.key for a in policy.actions)
    else:
        keys=policy.keys
    if key not in keys:
        raise ValueError("Demonstration action outside policy catalog")
    return keys.index(key)


class DemonstrationStore:
    def __init__(self,profile,game):
        if game not in GAMES_ALLOWED:
            raise ValueError("Unsupported demonstration environment")
        self.profile,self.game=profile,game
        self.scope,self.caps=game_scope(profile,game)

    def connect(self,*,write=False):
        path=self.profile.root/"demonstrations.sqlite3"
        if path.is_symlink():
            raise ValueError("Invalid demonstration store path")
        if write:
            return sqlite3.connect(path,timeout=10)
        if not path.is_file():
            raise ValueError("No recorded demonstrations")
        return sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=10)

    def _examples(self,record,policy):
        session=record["session"]
        split_seed(record["split"],record["seed"])
        if (not isinstance(session,str) or not SESSION.fullmatch(session) or
                record["source"] not in ("operator-sequence","frozen-agent") or
                not isinstance(record["source_id"],str) or not DIGEST.fullmatch(record["source_id"]) or
                not isinstance(record["initial_frame"],str) or not DIGEST.fullmatch(record["initial_frame"])):
            raise ValueError("Invalid demonstration provenance")
        path=self.profile.root/"sessions"/session
        events=[json.loads(line) for line in _read(path/"events.jsonl",MAX_LOG_BYTES).splitlines()]
        if not events or any(not isinstance(e,dict) for e in events):
            raise ValueError("Invalid demonstration recording")
        config=[e for e in events if e.get("event")=="configuration"]
        context=dict(game=self.game,seed=record["seed"],split=record["split"],source=record["source"],source_id=record["source_id"])
        if (len(config)!=1 or config[0].get("demonstration")!=context or config[0].get("mode")!="demonstration-"+record["split"] or
                config[0].get("learn") is not True or config[0].get("action_capabilities")!=self.caps.describe() or
                config[0].get("objective") is not None or config[0].get("temporal_samples")):
            raise ValueError("Demonstration recording scope or split differs")
        if events[-1].get("event")!="session_end" or events[-1].get("terminal") is not True or any(e.get("event")=="session_error" for e in events):
            raise ValueError("Demonstration must be a complete native success")
        acts=[e for e in events if e.get("event") in ("action_request","action_result")]
        n=record["steps"]
        if type(n) is not int or not 1<=n<=GAMES_ALLOWED[self.game] or len(acts)!=2*n or events[-1].get("steps")!=n:
            raise ValueError("Invalid demonstration trajectory length")
        with closing(self.profile.connect()) as db:
            rows=db.execute("SELECT step,before_hash,after_hash,key,reward,reward_source FROM evidence WHERE session=? ORDER BY step LIMIT ?",
                            (session,GAMES_ALLOWED[self.game]+1)).fetchall()
        if len(rows)!=n or rows[0][1]!=record["initial_frame"]:
            raise ValueError("Demonstration evidence differs")
        # Validate seed/split identity without exposing simulator state to the policy.
        env=GAMES[self.game][0]()
        try:
            env.reset(record["seed"])
            if env.observe().digest!=record["initial_frame"]:
                raise ValueError("Demonstration initial frame differs from reserved seed")
        finally:
            env.close()
        examples=[]
        executed=[]
        total=0.
        size=0
        for i,(step,before,after,key,reward,source) in enumerate(rows):
            request,outcome=acts[2*i:2*i+2]
            if (step!=i or request.get("event")!="action_request" or outcome.get("event")!="action_result" or
                    request.get("step")!=i or outcome.get("step")!=i or request.get("key")!=key or
                    source!="native" or outcome.get("reward_source")!="native" or
                    type(reward) not in (int,float) or not 0<=reward<=1e6 or outcome.get("reward")!=reward or
                    outcome.get("terminal") is not (i==n-1) or i and before!=rows[i-1][2]):
                raise ValueError("Demonstration contains invalid or negative native feedback")
            action=_action(key,self.caps)
            if request.get("action")!=action_dict(action):
                raise ValueError("Demonstration action representation differs")
            executed.append(action_dict(action))
            png=_frame(path,request.get("before"),before)
            _frame(path,outcome.get("after"),after)
            size+=len(png)
            if size>MAX_DATA_BYTES:
                raise ValueError("Demonstration byte budget exceeded")
            examples.append((png,_label(policy,key)))
            total+=reward
        if record["source"]=="operator-sequence" and sha256(canonical(executed).encode()).hexdigest()!=record["source_id"]:
            raise ValueError("Executed operator demonstration differs from declared sequence")
        if total<=0 or total!=record["reward"] or events[-1].get("reward")!=total:
            raise ValueError("Demonstration must have positive native return")
        return examples

    def add(self,record,policy):
        examples=self._examples(record,policy)
        size=sum(len(png) for png,_ in examples)
        payload=canonical(record)
        with closing(self.connect(write=True)) as db,db:
            db.execute("CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY CHECK(id=1),scope TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS demonstrations (session TEXT PRIMARY KEY,record TEXT NOT NULL,bytes INTEGER NOT NULL)")
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR IGNORE INTO metadata VALUES (1,?)",(canonical(self.scope),))
            if db.execute("SELECT scope FROM metadata WHERE id=1").fetchone()[0]!=canonical(self.scope):
                raise ValueError("Demonstration store scope differs")
            count,used=db.execute("SELECT COUNT(*),COALESCE(SUM(bytes),0) FROM demonstrations").fetchone()
            if count>=MAX_SESSIONS or used+size>MAX_DATA_BYTES:
                raise ValueError("Demonstration storage budget exhausted")
            db.execute("INSERT INTO demonstrations VALUES (?,?,?)",(record["session"],payload,size))

    def records(self):
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            row=db.execute("SELECT scope FROM metadata WHERE id=1").fetchone()
            if row!=(canonical(self.scope),):
                raise ValueError("Demonstration store scope differs")
            rows=db.execute("SELECT session,CASE WHEN length(record)<=8192 THEN record END FROM demonstrations ORDER BY session LIMIT ?",(MAX_SESSIONS+1,)).fetchall()
        if len(rows)>MAX_SESSIONS:
            raise ValueError("Demonstration store exceeds budget")
        result=[]
        for session,payload in rows:
            if not isinstance(payload,str):
                raise ValueError("Invalid demonstration metadata")
            record=json.loads(payload)
            if not isinstance(record,dict) or set(record)!={"session","split","seed","source","source_id","steps","reward","initial_frame"} or record["session"]!=session or canonical(record)!=payload:
                raise ValueError("Invalid demonstration metadata")
            split_seed(record["split"],record["seed"])
            result.append(record)
        return result

    def dataset(self,policy,*,selected=None):
        records=self.records()
        if selected is not None:
            if (not isinstance(selected,list) or not 1<=len(selected)<=MAX_SESSIONS or
                    any(not isinstance(s,str) or not SESSION.fullmatch(s) for s in selected) or len(set(selected))!=len(selected)):
                raise ValueError("Invalid selected demonstration IDs")
            records=[record for record in records if record["session"] in selected]
            if {r["session"] for r in records}!=set(selected):
                raise ValueError("Missing selected demonstration")
        data={"train":[],"development":[]}
        size=0
        for record in records:
            examples=self._examples(record,policy)
            size+=sum(len(png) for png,_ in examples)
            if size>MAX_DATA_BYTES or sum(map(len,data.values()))+len(examples)>MAX_EXAMPLES:
                raise ValueError("Demonstration dataset exceeds budget")
            data[record["split"]].extend(examples)
        if not all(data.values()):
            raise ValueError("Both training and development demonstrations are required")
        return records,data


def record_demonstration(profile,game,*,split,seed,operator_actions=None,teacher_root=None,teacher_checkpoint=None):
    if game not in GAMES_ALLOWED:
        raise ValueError("Unsupported demonstration environment")
    split_seed(split,seed)
    operator=operator_actions is not None
    teacher=teacher_root is not None and teacher_checkpoint is not None
    if operator==teacher or (teacher_root is None)!=(teacher_checkpoint is None):
        raise ValueError("Choose exactly one explicit operator sequence or frozen teacher")
    profile.bind_environment(game)
    store=DemonstrationStore(profile,game)
    if (profile.root/"demonstrations.sqlite3").exists() and len(store.records())>=MAX_SESSIONS:
        raise ValueError("Demonstration session budget exhausted")
    base=new_policy(store.scope,store.caps,0,"cpu")
    if operator:
        actions=parse_actions(operator_actions,base,GAMES_ALLOWED[game])
        source="operator-sequence"
        source_id=sha256(canonical([action_dict(a) for a in actions]).encode()).hexdigest()
        model=OperatorSequence(actions,store.caps)
    else:
        if Path(teacher_root).resolve()==profile.root.resolve():
            raise ValueError("Teacher and demonstration profiles must be distinct")
        model,_=NeuralCheckpoints(ReadOnlyNeuralProfile(teacher_root),game).load(teacher_checkpoint)
        source,source_id="frozen-agent",teacher_checkpoint
    env=GAMES[game][0]()
    try:
        env.reset(seed)
    except BaseException:
        env.close()
        raise
    result=run_episode(env,profile,model,GAMES[game][1],learn=True,mode="demonstration-"+split,
                       max_steps=GAMES_ALLOWED[game],expected_capabilities=store.caps,
                       demonstration=dict(game=game,seed=seed,split=split,source=source,source_id=source_id))
    record=dict(session=result.session,split=split,seed=seed,source=source,source_id=source_id,
                steps=result.steps,reward=result.reward,initial_frame=result.initial_frame)
    store.add(record,base)
    return record
