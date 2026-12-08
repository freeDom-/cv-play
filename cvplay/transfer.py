"""Controlled candidate-only transfer to the moving fixture's initial click task."""
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import asdict

from .actions import capabilities_for
from .benchmark_games import SPLIT_SEEDS
from .core import Skill
from .discovery import RelativeActionModel
from .engine import run_episode
from .knowledge_library import KnowledgeLibrary,_entry
from .moving import MovingPuzzle
from .reasoning_artifacts import ReasoningArtifacts
from .storage import Profile

GAME="moving"
CAPS=capabilities_for(MovingPuzzle)
MAX_CANDIDATES=16
GOAL="Achieve the first native objective"


def _run(profile,seed,*,skills=None,model=None,learn=False):
    env=MovingPuzzle()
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
    for raw in entries:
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
        candidates.append(entry)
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
    a,b=development["summary"].values()
    accepted=a["positive"]==len(SPLIT_SEEDS["development"]) and a["mean_reward"]>=b["mean_reward"] and _summary(train_a)["mean_reward"]>_summary(train_b)["mean_reward"]
    payload=dict(schema_version=1,game=GAME,capabilities=CAPS.describe(),task="first-native-objective",
                 entries=candidates,scratch=[s.to_dict() for s in baseline],
                 train=dict(candidate=train_a,scratch=train_b,summary=dict(candidate=_summary(train_a),scratch=_summary(train_b))),
                 development=development,accepted=accepted,promotion=False)
    ident=ReasoningArtifacts(root).save("transfer-v1",payload)
    return dict(artifact=ident,**payload,holdout_evaluated=False)


def evaluate_transfer(root,ident):
    payload=ReasoningArtifacts(root).load("transfer-v1",ident)
    if payload.get("schema_version")!=1 or payload.get("game")!=GAME or payload.get("capabilities")!=CAPS.describe() or payload.get("promotion") is not False:
        raise ValueError("Transfer artifact scope differs")
    skills=_catalog(payload["entries"])
    baseline=[Skill.parse(s) for s in payload["scratch"]]
    for skill in baseline:
        CAPS.authorize(skill.action)
    report=_evaluate(skills,baseline,SPLIT_SEEDS["holdout"])
    a,b=report["summary"].values()
    return dict(artifact=ident,split="holdout",evaluation=report,validated=payload["accepted"] and a["positive"]==len(SPLIT_SEEDS["holdout"]) and a["mean_reward"]>=b["mean_reward"],
                full_game_completed=False,promotion=False,public_holdout=True)
