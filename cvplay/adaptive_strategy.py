"""Development-only adaptive strategy selection in one target game."""
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sqlite3

from .actions import capabilities_for
from .algorithms import create_algorithm
from .benchmark_games import SPLIT_SEEDS
from .benchmarks import RandomBaseline
from .core import Decision,Skill
from .dynamic_planning import Curriculum
from .engine import run_episode
from .knowledge_library import KnowledgeLibrary,_entry
from .learning_run import _gate
from .reasoning_artifacts import ReasoningArtifacts
from .relative import RelativeSkill
from .storage import Profile,canonical
from .transfer import _catalog as transfer_catalog
from .transfer_game import TransferChallenge

GAME="transfer-challenge"
CAPS=capabilities_for(TransferChallenge)
KIND="adaptive-strategy-v1"
GOAL="Complete the visible objective"
MAX_STEPS=8
ROUNDS=2
MAX_ENTRIES=16


class TransferExplorer:
    """Source skills propose actions only; native target feedback qualifies them."""
    def __init__(self,skills):
        self.skills=tuple(skills)
        self.blocked=set()
        self.pending=None
        self.fallback=create_algorithm("relative-v1")

    def decide_action(self,obs,caps,history,goal):
        if caps!=CAPS:
            raise ValueError("Transfer target capabilities changed")
        candidates=[]
        for skill in self.skills:
            if skill in self.blocked:
                continue
            action=skill.resolve(obs) if isinstance(skill,RelativeSkill) else skill.action if skill.matches(obs) else None
            if action is not None:
                caps.authorize(action)
                candidates.append((action,skill))
        if candidates and len({action for action,_ in candidates})==1:
            action,skill=candidates[0]
            self.pending=skill
            return Decision(action,"Candidate-only transfer test",skill)
        self.pending=None
        return self.fallback.decide_action(obs,caps,history,goal)

    def observe_action_outcome(self,obs,action,outcome,reward_source):
        if self.pending is not None:
            if reward_source!="native" or outcome.reward is None or outcome.reward<=0:
                self.blocked.add(self.pending)
            self.pending=None
        else:
            self.fallback.observe_action_outcome(obs,action,outcome,reward_source)


def _run(profile,seed,*,skills=(),model=None,steps=MAX_STEPS,learn=False):
    env=TransferChallenge()
    try:
        env.reset(seed)
    except BaseException:
        env.close()
        raise
    result=run_episode(env,profile,model,GOAL,skills=skills,learn=learn,
                       mode="train" if learn else "evaluate",max_steps=steps,
                       refresh_unchanged=True,expected_capabilities=CAPS)
    if result.unknown_rewards or result.http_requests:
        raise ValueError("Strategy requires native offline feedback")
    return dict(asdict(result),seed=seed)


def _catalog(raw):
    if not isinstance(raw,list) or len(raw)>100:
        raise ValueError("Invalid strategy skill catalog")
    skills=[Skill.parse(s) for s in raw]
    for skill in skills:
        CAPS.authorize(skill.action)
    return skills


def _digest(raw):
    return sha256(canonical(raw).encode()).hexdigest()


def _evaluate(skills,split):
    if split not in ("development","holdout"):
        raise ValueError("Invalid strategy evaluation split")
    results={name:[] for name in ("empty","candidate","random")}
    with TemporaryDirectory(prefix="cv-play-strategy-") as directory:
        profile=Profile(Path(directory))
        for index,seed in enumerate(SPLIT_SEEDS[split]):
            names=tuple(results)
            shift=index%len(names)
            for name in names[shift:]+names[:shift]:
                row=_run(profile,seed,skills=skills if name=="candidate" else (),
                         model=RandomBaseline(seed) if name=="random" else None)
                row.pop("session")
                results[name].append(row)
            if len({rows[-1]["initial_frame"] for rows in results.values()})!=1:
                raise ValueError("Strategy paired initial frames differ")
    summary={name:dict(mean_reward=sum(r["reward"] or 0 for r in rows)/len(rows),
                        terminal_rate=sum(r["terminal"] for r in rows)/len(rows),
                        mean_steps=sum(r["steps"] for r in rows)/len(rows)) for name,rows in results.items()}
    return dict(split=split,seeds=list(SPLIT_SEEDS[split]),results=results,summary=summary,promotion=False)


def _success(level,row):
    if level==1:
        return row["steps"]==1 and row["reward"]==1
    return row["terminal"] and row["reward"]==2


def _train(root,name,source):
    profile=Profile(root)
    profile.bind_environment(GAME)
    model=TransferExplorer(source) if name=="transfer-relative" else create_algorithm(name+"-v1")
    curriculum=Curriculum()
    rows=[]
    for _ in range(ROUNDS):
        for seed in SPLIT_SEEDS["train"]:
            level=curriculum.level
            row=_run(profile,seed,model=model,steps=1 if level==1 else MAX_STEPS,learn=True)
            after=curriculum.observe(_success(level,row))
            rows.append(dict(row,level=level,next_level=after))
    raw=[s.to_dict() for s in profile.candidates()]
    report=_evaluate(_catalog(raw),"development")
    if {r["initial_frame"] for r in rows}&_frames(report):
        raise ValueError("Strategy train/development overlap")
    return dict(name=name,skills=raw,policy_sha256=_digest(raw),training=rows,development=report,
                training_actions=sum(r["steps"] for r in rows))


def _frames(report):
    return {r["initial_frame"] for rows in report["results"].values() for r in rows}


def _select(rows):
    eligible=[r for r in rows if r["skills"] and _gate(r["development"],"development")]
    if not eligible:
        return None
    return min(eligible,key=lambda r:(-r["development"]["summary"]["candidate"]["mean_reward"],
            r["development"]["summary"]["candidate"]["mean_steps"],r["training_actions"],r["name"]))["name"]


def _scope():
    return dict(schema_version=1,game=GAME,capabilities=CAPS.describe(),
                train=list(SPLIT_SEEDS["train"]),development=list(SPLIT_SEEDS["development"]),
                rounds=ROUNDS,max_steps=MAX_STEPS,source_authority="candidate-only")


def train_strategy(root,*,library=None):
    root=Path(root)
    entries=[]
    if library is not None:
        lib=KnowledgeLibrary(library)
        if root.resolve()==lib.root.resolve() or lib.root.resolve() in root.resolve().parents:
            raise ValueError("Strategy profile must be separate from knowledge library")
        for entry in lib.entries():
            try:
                CAPS.authorize(_entry({k:v for k,v in entry.items() if k!="id"}).action)
            except ValueError:
                continue
            entries.append(entry)
            if len(entries)>=MAX_ENTRIES:
                break
    source=transfer_catalog(entries) if entries else []
    root.mkdir(parents=True,exist_ok=False)
    names=["adaptive","relative"]+(["transfer-relative"] if source else [])
    rows=[_train(root/name,name,source) for name in names]
    payload=dict(scope=_scope(),entries=entries,candidates=rows,selected=_select(rows),
                 promotion=False,holdout_evaluated=False)
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def _verify_training(root,row):
    path=root/"knowledge.sqlite3"
    if root.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("Missing strategy training profile")
    training=row["training"]
    seeds=list(SPLIT_SEEDS["train"])*ROUNDS
    if not isinstance(training,list) or len(training)!=len(seeds):
        raise ValueError("Invalid strategy training audit")
    curriculum=Curriculum()
    sessions=set()
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        if db.execute("SELECT value FROM metadata WHERE key='environment'").fetchone()!=(GAME,):
            raise ValueError("Strategy training environment differs")
        for seed,item in zip(seeds,training):
            level=curriculum.level
            if (item["seed"]!=seed or item["level"]!=level or item["session"] in sessions or
                    type(item["steps"]) is not int or not 0<=item["steps"]<=(1 if level==1 else MAX_STEPS) or
                    item["unknown_rewards"] or item["http_requests"]):
                raise ValueError("Strategy curriculum audit differs")
            sessions.add(item["session"])
            evidence=db.execute("SELECT step,before_hash,reward,reward_source FROM evidence WHERE session=? ORDER BY step LIMIT ?",
                                (item["session"],MAX_STEPS+1)).fetchall()
            if (len(evidence)!=item["steps"] or
                    any(step!=i or reward not in (-1,1) or source!="native" for i,(step,_,reward,source) in enumerate(evidence)) or
                    (evidence and (evidence[0][1]!=item["initial_frame"] or sum(r[2] for r in evidence)!=item["reward"])) or
                    (not evidence and item["reward"] is not None) or
                    curriculum.observe(_success(level,item))!=item["next_level"]):
                raise ValueError("Strategy curriculum evidence differs")
        actual={r[0] for r in db.execute("SELECT DISTINCT session FROM evidence LIMIT ?",(len(sessions)+1,))}
        if not actual<=sessions:
            raise ValueError("Unexpected strategy training sessions")
        catalog=[json.loads(r[0]) for r in db.execute("""SELECT skill FROM evidence
            WHERE skill IS NOT NULL AND reward_source='native' GROUP BY skill
            HAVING SUM(CASE WHEN reward>0 THEN 1 ELSE 0 END)>=1
            AND SUM(CASE WHEN reward<=0 THEN 1 ELSE 0 END)=0 ORDER BY skill LIMIT 100""")]
    if catalog!=row["skills"] or row["training_actions"]!=sum(r["steps"] for r in training):
        raise ValueError("Strategy candidate or action budget differs")


def evaluate_strategy(root,ident):
    root=Path(root)
    payload=ReasoningArtifacts(root).load(KIND,ident)
    if (set(payload)!={"scope","entries","candidates","selected","promotion","holdout_evaluated"} or
            payload["scope"]!=_scope() or payload["promotion"] is not False or payload["holdout_evaluated"] is not False):
        raise ValueError("Strategy artifact scope differs")
    if payload["entries"]:
        transfer_catalog(payload["entries"])
    rows=payload["candidates"]
    names=["adaptive","relative"]+(["transfer-relative"] if payload["entries"] else [])
    if not isinstance(rows,list) or [r["name"] for r in rows]!=names:
        raise ValueError("Strategy candidate identities differ")
    train_frames=set()
    development_frames=set()
    for row in rows:
        _verify_training(root/row["name"],row)
        skills=_catalog(row["skills"])
        if row["policy_sha256"]!=_digest(row["skills"]):
            raise ValueError("Frozen strategy digest differs")
        report=_evaluate(skills,"development")
        if report!=row["development"]:
            raise ValueError("Strategy development evidence differs")
        train_frames.update(r["initial_frame"] for r in row["training"])
        development_frames.update(_frames(report))
    if train_frames&development_frames:
        raise ValueError("Strategy train/development overlap")
    selected=_select(rows)
    if selected!=payload["selected"]:
        raise ValueError("Strategy development selection differs")
    if selected is None:
        return dict(artifact=ident,selected=None,validated=False,holdout_evaluated=False,promotion=False)
    winner=next(r for r in rows if r["name"]==selected)
    report=_evaluate(_catalog(winner["skills"]),"holdout")
    overlap=len(_frames(report)&(train_frames|development_frames))
    return dict(artifact=ident,selected=selected,evaluation=report,holdout_initial_frame_overlap=overlap,
                validated=overlap==0 and _gate(report,"holdout"),holdout_evaluated=True,promotion=False)
