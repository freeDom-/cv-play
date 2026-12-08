"""Controlled candidate-only transfer to the independent distractor fixture's initial click task."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import json

from .actions import capabilities_for
from .benchmark_games import SPLIT_SEEDS
from .core import Skill
from .discovery import RelativeActionModel
from .engine import run_episode
from .knowledge_library import KnowledgeLibrary,_entry
from .transfer_game import TransferChallenge
from .reasoning_artifacts import ReasoningArtifacts
from .storage import Profile,canonical
from .replay import _frame,_read,MAX_LOG_BYTES,_action,DIGEST

GAME="transfer-challenge"
CAPS=capabilities_for(TransferChallenge)
MAX_CANDIDATES=16
GOAL="Achieve the first native objective"


def _run(profile,seed,*,skills=None,model=None,learn=False):
    env=TransferChallenge()
    try:
        env.reset(seed)
    except BaseException:
        env.close()
        raise
    result=run_episode(env,profile,model,GOAL,skills=skills,learn=learn,
                       mode="train" if learn else "evaluate",max_steps=1,expected_capabilities=CAPS)
    if result.unknown_rewards or result.steps not in (0,1) or result.http_requests:
        raise ValueError("Invalid transfer native evidence")
    if result.steps and result.reward not in (-1,1):
        raise ValueError("Unexpected transfer reward")
    path=profile.root/"sessions"/result.session
    events=[json.loads(line) for line in _read(path/"events.jsonl",MAX_LOG_BYTES).splitlines()]
    if not events or any(not isinstance(e,dict) or e.get("event")=="session_error" for e in events):
        raise ValueError("Invalid transfer recording")
    cfg=[e for e in events if e.get("event")=="configuration"]
    if len(cfg)!=1 or cfg[0].get("action_capabilities")!=CAPS.describe() or cfg[0].get("learn") is not learn or cfg[0].get("objective") is not None:
        raise ValueError("Transfer recording scope differs")
    end=events[-1]
    if end.get("event")!="session_end" or end.get("steps")!=result.steps or end.get("reward")!=result.reward or end.get("terminal") is not result.terminal:
        raise ValueError("Transfer recording totals differ")
    actions=[e for e in events if e.get("event") in ("action_request","action_result")]
    if len(actions)!=2*result.steps:
        raise ValueError("Incomplete transfer recording")
    if actions:
        request,outcome=actions
        if request.get("event")!="action_request" or outcome.get("event")!="action_result" or request.get("step")!=0 or outcome.get("step")!=0 or outcome.get("reward_source")!="native" or outcome.get("reward")!=result.reward or outcome.get("terminal") is not result.terminal:
            raise ValueError("Transfer native evidence differs")
        _action(request.get("key"),CAPS)
        _frame(path,request.get("before"),result.initial_frame)
        after=outcome.get("after")
        if not isinstance(after,str) or not after.endswith(".png"):
            raise ValueError("Invalid transfer result frame")
        _frame(path,after,after[:-4])
    return dict(seed=seed,initial_frame=result.initial_frame,steps=result.steps,reward=result.reward,
                terminal=result.terminal,http_requests=result.http_requests)


def _summary(rows):
    return dict(episodes=len(rows),actions=sum(r["steps"] for r in rows),
                positive=sum(r["reward"]==1 for r in rows),negative=sum(r["reward"]==-1 for r in rows),
                abstained=sum(r["steps"]==0 for r in rows),
                mean_reward=sum(r["reward"] or 0 for r in rows)/len(rows))


def _paired(a,b):
    if any(x["initial_frame"]!=y["initial_frame"] for x,y in zip(a,b)):
        raise ValueError("Transfer paired frames differ")


def _catalog(entries):
    if not isinstance(entries,list) or not 1<=len(entries)<=MAX_CANDIDATES:
        raise ValueError("Invalid transfer candidate budget")
    skills=[]
    for row in entries:
        if not isinstance(row,dict) or "id" not in row:
            raise ValueError("Invalid transfer entry identity")
        raw={k:v for k,v in row.items() if k!="id"}
        if sha256(canonical(raw).encode()).hexdigest()!=row["id"]:
            raise ValueError("Transfer entry checksum differs")
        skill=_entry(raw)
        if raw["game"]==GAME:
            raise ValueError("Transfer requires a different source game")
        CAPS.authorize(skill.action)
        if skill not in skills:
            skills.append(skill)
    return skills


def _evaluate(skills,scratch,seeds):
    with TemporaryDirectory(prefix="cv-play-transfer-eval-") as root:
        profile=Profile(Path(root))
        profile.bind_environment(GAME)
        a=[_run(profile,s,skills=skills) for s in seeds]
        b=[_run(profile,s,skills=scratch) for s in seeds]
    _paired(a,b)
    return dict(candidate=a,scratch=b,summary=dict(candidate=_summary(a),scratch=_summary(b)))


def train_transfer(root,library):
    root=Path(root)
    lib=KnowledgeLibrary(library)
    if root.resolve()==lib.root.resolve() or lib.root.resolve() in root.resolve().parents:
        raise ValueError("Transfer profile must be separate from library")
    candidates=[]
    for row in lib.entries():
        if row["game"]==GAME:
            continue
        entry={k:v for k,v in row.items() if k!="id"}
        try:
            CAPS.authorize(_entry(entry).action)
        except ValueError:
            continue
        candidates.append(row)
    skills=_catalog(candidates)
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="cv-play-transfer-train-") as directory:
        profile=Profile(Path(directory))
        profile.bind_environment(GAME)
        scratch=RelativeActionModel()
        train_a=[_run(profile,s,skills=skills) for s in SPLIT_SEEDS["train"]]
        train_b=[_run(profile,s,model=scratch,learn=True) for s in SPLIT_SEEDS["train"]]
        baseline=profile.candidates()
    _paired(train_a,train_b)
    development=_evaluate(skills,baseline,SPLIT_SEEDS["development"])
    training=dict(candidate=train_a,scratch=train_b,summary=dict(candidate=_summary(train_a),scratch=_summary(train_b)))
    if _frames(training)&_frames(development):
        raise ValueError("Transfer target train/development overlap")
    accepted=_qualifies(training,development)
    payload=dict(schema_version=1,game=GAME,capabilities=CAPS.describe(),task="first-native-objective",
                 entries=candidates,scratch=[s.to_dict() for s in baseline],
                 train=training,
                 development=development,accepted=accepted,promotion=False,source_training_history_verified=False)
    ident=ReasoningArtifacts(root).save("transfer-v1",payload)
    return dict(artifact=ident,**payload,holdout_evaluated=False)


def _frames(report):
    return {row["initial_frame"] for arm in ("candidate","scratch") for row in report[arm]}


def _qualifies(train,development):
    a,b=development["summary"]["candidate"],development["summary"]["scratch"]
    return (a["positive"]==len(SPLIT_SEEDS["development"]) and a["mean_reward"]>=b["mean_reward"] and
            train["summary"]["candidate"]["mean_reward"]>train["summary"]["scratch"]["mean_reward"])


def _validate_report(report,split):
    if not isinstance(report,dict) or set(report)!={"candidate","scratch","summary"}:
        raise ValueError("Invalid transfer report")
    seeds=SPLIT_SEEDS[split]
    for arm in ("candidate","scratch"):
        rows=report[arm]
        if not isinstance(rows,list) or len(rows)!=len(seeds):
            raise ValueError("Invalid transfer episode count")
        for seed,row in zip(seeds,rows):
            if (not isinstance(row,dict) or set(row)!={"seed","initial_frame","steps","reward","terminal","http_requests"} or
                    type(row["seed"]) is not int or row["seed"]!=seed or not isinstance(row["initial_frame"],str) or not DIGEST.fullmatch(row["initial_frame"]) or
                    type(row["steps"]) is not int or row["steps"] not in (0,1) or row["terminal"] is not False or
                    type(row["http_requests"]) is not int or row["http_requests"]!=0 or
                    (row["steps"]==0 and row["reward"] is not None) or
                    (row["steps"]==1 and (type(row["reward"]) not in (int,float) or row["reward"] not in (-1,1)))):
                raise ValueError("Invalid transfer native episode")
    _paired(report["candidate"],report["scratch"])
    if report["summary"]!={arm:_summary(report[arm]) for arm in ("candidate","scratch")}:
        raise ValueError("Transfer summary differs")


def evaluate_transfer(root,ident):
    payload=ReasoningArtifacts(root).load("transfer-v1",ident)
    if (set(payload)!={"schema_version","game","capabilities","task","entries","scratch","train","development","accepted","promotion","source_training_history_verified"} or
            payload["schema_version"]!=1 or payload["game"]!=GAME or payload["capabilities"]!=CAPS.describe() or
            payload["task"]!="first-native-objective" or payload["promotion"] is not False or
            payload["source_training_history_verified"] is not False or type(payload["accepted"]) is not bool):
        raise ValueError("Transfer artifact scope differs")
    skills=_catalog(payload["entries"])
    if not isinstance(payload["scratch"],list) or len(payload["scratch"])>100:
        raise ValueError("Invalid scratch catalog")
    baseline=[Skill.parse(s) for s in payload["scratch"]]
    for skill in baseline:
        CAPS.authorize(skill.action)
    _validate_report(payload["train"],"train")
    _validate_report(payload["development"],"development")
    if _frames(payload["train"])&_frames(payload["development"]) or payload["accepted"]!=_qualifies(payload["train"],payload["development"]):
        raise ValueError("Transfer acceptance differs")
    report=_evaluate(skills,baseline,SPLIT_SEEDS["holdout"])
    a,b=report["summary"]["candidate"],report["summary"]["scratch"]
    overlap=len(_frames(report)&(_frames(payload["train"])|_frames(payload["development"])))
    return dict(artifact=ident,split="holdout",evaluation=report,validated=payload["accepted"] and a["positive"]==len(SPLIT_SEEDS["holdout"]) and a["mean_reward"]>=b["mean_reward"] and overlap==0,
                holdout_initial_frame_overlap=overlap,source_training_history_verified=False,full_game_completed=False,promotion=False,public_holdout=True)
