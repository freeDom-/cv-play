"""Bounded development-guided refinement of declarative visual skills.

Only training frames reach an optionally authorized model. Development metrics
may guide the next attempt; final holdout is read-only and never model-visible.
No executable tools, approval changes or cross-profile champion promotion.
"""
from contextlib import closing
from pathlib import Path
import json
import re
import sqlite3

from .algorithms import create_algorithm
from .benchmark_v2 import VisualRelay,SCOPE,SEEDS,MAX_STEPS,GOAL,evaluate_frozen_v2,_digest
from .core import Skill,Decision
from .engine import run_episode
from .learning_run import _gate
from .reasoning_artifacts import ReasoningArtifacts
from .storage import Profile
from .replay import _read,MAX_LOG_BYTES

KIND="skill-refinement-v1"
MAX_ROUNDS=3
MAX_CANDIDATES=100


def _limits(rounds,max_steps):
    if (type(rounds) is not int or not 1<=rounds<=MAX_ROUNDS or
            type(max_steps) is not int or not 1<=max_steps<=MAX_STEPS):
        raise ValueError("Invalid skill refinement limits")


def _scope(max_steps):
    return dict(schema_version=1,environment=SCOPE,capabilities=VisualRelay.action_capabilities.describe(),
                train=list(SEEDS["train"]),development=list(SEEDS["development"]),max_steps=max_steps)


class Proposer:
    def __init__(self,model,feedback,budget):
        self.model=model
        self.feedback=feedback
        self.budget=budget
        self.decisions=0

    @property
    def calls(self):
        value=getattr(self.model,"calls",0)
        return value if type(value) is int and value>=0 else 0

    def decide_action(self,obs,caps,history,goal):
        if self.decisions>=self.budget:
            return Decision(None,"Refinement request budget exhausted")
        self.decisions+=1
        context=history[-19:]
        if self.feedback is not None:
            context=[dict(development_feedback=self.feedback)]+context
        return self.model.decide_action(obs,caps,context,goal)

    def observe_action_outcome(self,obs,action,outcome,reward_source):
        hook=getattr(self.model,"observe_action_outcome",None)
        if callable(hook):
            hook(obs,action,outcome,reward_source)


def _feedback(report):
    candidate=report["summary"]["candidate"]
    return dict(mean_reward=candidate["mean_reward"],terminal_rate=candidate["terminal_rate"],
                mean_steps=candidate["mean_steps"],candidate_failed=not _gate(report,"development"),
                instruction="Improve the next declarative visual candidate from training evidence only.")


def _select(rows):
    eligible=[r for r in rows if r["skills"] and _gate(r["development"],"development")]
    if not eligible:
        return None
    return min(eligible,key=lambda r:(-r["development"]["summary"]["candidate"]["mean_reward"],
               r["development"]["summary"]["candidate"]["mean_steps"],len(r["skills"]),r["round"]))["round"]


def _catalog(raw):
    if not isinstance(raw,list) or len(raw)>MAX_CANDIDATES:
        raise ValueError("Invalid declarative candidate catalog")
    skills=[Skill.parse(item) for item in raw]
    caps=VisualRelay.action_capabilities
    for skill in skills:
        caps.authorize(skill.action)
    return skills


def _train_round(root,proposer,max_steps):
    profile=Profile(root)
    profile.bind_environment(SCOPE)
    sessions=[]
    frames=[]
    for seed in SEEDS["train"]:
        env=VisualRelay()
        try:
            env.reset(seed)
        except BaseException:
            env.close()
            raise
        result=run_episode(env,profile,proposer,GOAL,learn=True,mode="train",
                           max_steps=max_steps,refresh_unchanged=True,
                           expected_capabilities=VisualRelay.action_capabilities)
        if result.unknown_rewards:
            raise ValueError("Skill refinement requires native training feedback")
        sessions.append(result.session)
        frames.append(result.initial_frame)
    skills=profile.candidates()
    return [s.to_dict() for s in skills],sessions,frames


def train_refinement(root,*,rounds=2,max_steps=MAX_STEPS,model=None,authorize_model=False):
    _limits(rounds,max_steps)
    if type(authorize_model) is not bool or authorize_model!=(model is not None):
        raise ValueError("Explicit model authorization is required")
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    rows=[]
    feedback=None
    for index in range(rounds):
        algorithm=model if model is not None else create_algorithm("relative-v1")
        proposer=Proposer(algorithm,feedback,len(SEEDS["train"])*max_steps)
        before=proposer.calls
        raw,sessions,frames=_train_round(root/f"attempt-{index:02d}",proposer,max_steps)
        skills=_catalog(raw)
        development=evaluate_frozen_v2(skills,split="development",max_steps=max_steps)
        if set(frames)&{r["initial_frame"] for arm in development["results"].values() for r in arm}:
            raise ValueError("Refinement training/development frames overlap")
        row=dict(round=index,skills=raw,policy_sha256=_digest(skills),training_sessions=sessions,
                 train_frames=frames,development=development,decisions=proposer.decisions,
                 http_requests=proposer.calls-before)
        rows.append(row)
        feedback=_feedback(development)
        # A development pass ends refinement, not a holdout trial.
        if _select(rows) is not None:
            break
    payload=dict(scope=_scope(max_steps),rounds=rows,requested_rounds=rounds,
                 selected_round=_select(rows),model_authorized=authorize_model,
                 promotion=False,holdout_evaluated=False)
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def _check_training(root,row):
    path=root/"knowledge.sqlite3"
    if not path.is_file() or path.is_symlink() or root.is_symlink():
        raise ValueError("Missing refinement training profile")
    sessions=row["training_sessions"]
    if (not isinstance(sessions,list) or len(sessions)!=len(SEEDS["train"]) or
            len(set(sessions))!=len(sessions) or any(type(s) is not str or re.fullmatch(r"[a-f0-9]{32}",s) is None for s in sessions)):
        raise ValueError("Invalid training session audit")
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        if db.execute("SELECT value FROM metadata WHERE key='environment'").fetchone()!=(SCOPE,):
            raise ValueError("Refinement profile scope differs")
        actual={r[0] for r in db.execute("SELECT DISTINCT session FROM evidence LIMIT ?",(len(sessions)+1,))}
        if not actual<=set(sessions):
            raise ValueError("Unexpected refinement training evidence")
        catalog=[json.loads(r[0]) for r in db.execute("""SELECT skill FROM evidence
            WHERE skill IS NOT NULL AND reward_source='native' GROUP BY skill
            HAVING SUM(CASE WHEN reward>0 THEN 1 ELSE 0 END)>=1
            AND SUM(CASE WHEN reward<=0 THEN 1 ELSE 0 END)=0 ORDER BY skill LIMIT 100""")]
    if catalog!=row["skills"]:
        raise ValueError("Refinement training catalog differs")
    frames=row["train_frames"]
    if not isinstance(frames,list) or len(frames)!=len(sessions):
        raise ValueError("Invalid training frame audit")
    for seed,session,expected in zip(SEEDS["train"],sessions,frames):
        env=VisualRelay()
        try:
            env.reset(seed)
            actual=env.observe().digest
        finally:
            env.close()
        events=[json.loads(line) for line in _read(root/"sessions"/session/"events.jsonl",MAX_LOG_BYTES).splitlines()]
        initial=[e for e in events if e.get("event")=="initial_observation"]
        configs=[e for e in events if e.get("event")=="configuration"]
        if (actual!=expected or len(initial)!=1 or initial[0].get("frame")!=actual+".png" or
                len(configs)!=1 or configs[0].get("mode")!="train" or configs[0].get("learn") is not True or
                not events or events[-1].get("event")!="session_end" or
                any(e.get("event")=="session_error" for e in events)):
            raise ValueError("Refinement training frame or session audit differs")


def evaluate_refinement(root,ident):
    root=Path(root)
    payload=ReasoningArtifacts(root).load(KIND,ident)
    if set(payload)!={"scope","rounds","requested_rounds","selected_round","model_authorized","promotion","holdout_evaluated"}:
        raise ValueError("Invalid refinement artifact")
    max_steps=payload["scope"]["max_steps"]
    _limits(payload["requested_rounds"],max_steps)
    rows=payload["rounds"]
    if (payload["scope"]!=_scope(max_steps) or payload["promotion"] is not False or
            payload["holdout_evaluated"] is not False or type(payload["model_authorized"]) is not bool or not isinstance(rows,list) or
            not 1<=len(rows)<=payload["requested_rounds"]):
        raise ValueError("Refinement artifact scope differs")
    training_frames=set()
    development_frames=set()
    for i,row in enumerate(rows):
        if row["round"]!=i:
            raise ValueError("Refinement attempt order differs")
        skills=_catalog(row["skills"])
        if row["policy_sha256"]!=_digest(skills):
            raise ValueError("Frozen skill digest differs")
        _check_training(root/f"attempt-{i:02d}",row)
        report=evaluate_frozen_v2(skills,split="development",max_steps=max_steps)
        if report!=row["development"]:
            raise ValueError("Refinement development report differs")
        training_frames.update(row["train_frames"])
        development_frames.update(r["initial_frame"] for arm in report["results"].values() for r in arm)
    if training_frames&development_frames:
        raise ValueError("Refinement train/development overlap")
    selected=_select(rows)
    if selected!=payload["selected_round"]:
        raise ValueError("Refinement selection differs")
    if selected is None:
        return dict(artifact=ident,validated=False,holdout_evaluated=False,promotion=False)
    report=evaluate_frozen_v2(_catalog(rows[selected]["skills"]),split="holdout",max_steps=max_steps)
    overlap=len((training_frames|development_frames)&{r["initial_frame"] for arm in report["results"].values() for r in arm})
    return dict(artifact=ident,selected_round=selected,evaluation=report,holdout_initial_frame_overlap=overlap,
                validated=overlap==0 and _gate(report,"holdout"),holdout_evaluated=True,promotion=False)
