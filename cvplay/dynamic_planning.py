"""Bounded receding-horizon planning and native-feedback curriculum scheduling.

The simulator proposes plans; only the existing engine may dispatch actions.
Curriculum advancement uses actual native returns and observed subgoal state.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import dataclass
import json
import random

from .benchmark_games import SPLIT_SEEDS
from .core import Action,Decision
from .engine import run_episode
from .generated_simulator import load_simulator,revalidate_development
from .reasoning_data import features,encode_features,SequencePolicy,GOAL
from .reasoning_game import ReasoningRelay,GAME,CAPS,MAX_STEPS
from .reasoning_artifacts import ReasoningArtifacts,DIGEST
from .replay import _frame,_read,MAX_LOG_BYTES
from .storage import Profile
from .world_model import decode_features

MAX_HORIZON=8
MAX_NODES=128
MAX_RECOVERIES=2
ADVANCE_AFTER=3
FALL_BACK_AFTER=2
CURRICULUM_ROUNDS=2
HORIZON=4


@dataclass(frozen=True)
class Plan:
    edges: tuple
    predicted_return: float
    confidence: float


def best_plan(simulator,state,*,horizon=HORIZON,blocked=frozenset()):
    if type(horizon) is not int or not 1<=horizon<=MAX_HORIZON:
        raise ValueError("Invalid planning horizon")
    state=decode_features(encode_features(state))
    queue=[(state,(),frozenset((state,)),0.,1.)]
    expanded=0
    candidates=[]
    while queue and expanded<MAX_NODES:
        current,path,seen,total,confidence=queue.pop(0)
        expanded+=1
        for key in CAPS.keys:
            if (current,key) in blocked:
                continue
            edge=simulator.transition(current,key)
            if edge is None:
                continue
            outcome=edge.consequence
            new_path=path+(edge,)
            value=total+outcome.reward
            support=min(confidence,edge.confidence)
            if outcome.terminal:
                if outcome.reward>0 and value>0:
                    candidates.append(Plan(new_path,value,support))
            elif len(new_path)<horizon and outcome.state not in seen:
                queue.append((outcome.state,new_path,seen|{outcome.state},value,support))
    if not candidates:
        return None
    return min(candidates,key=lambda plan:(-plan.predicted_return,-plan.confidence,len(plan.edges),
                                           tuple(edge.action for edge in plan.edges)))


class PlannerPolicy:
    def __init__(self,simulator,*,horizon=HORIZON,max_recoveries=MAX_RECOVERIES):
        if type(horizon) is not int or not 1<=horizon<=MAX_HORIZON or type(max_recoveries) is not int or not 0<=max_recoveries<=MAX_RECOVERIES:
            raise ValueError("Invalid planner limits")
        self.simulator=simulator
        self.horizon=horizon
        self.max_recoveries=max_recoveries
        self.recoveries=0
        self.blocked=set()
        self.decisions=[]
        self.stop=None

    def decide(self,obs,allowed_keys,history,goal):
        if tuple(allowed_keys)!=CAPS.keys:
            raise ValueError("Planner action scope differs")
        state=features(obs.png)
        if self.stop:
            return Decision(None)
        if self.decisions:
            previous=self.decisions[-1]
            if not history or not isinstance(history[-1],dict):
                raise ValueError("Planner lacks actual action feedback")
            actual=history[-1]
            if (actual.get("before")!=previous["before_hash"] or actual.get("after")!=obs.digest or
                    actual.get("key")!=previous["action"] or actual.get("reward_source")!="native"):
                raise ValueError("Planner feedback provenance differs")
            if (encode_features(state)!=previous["expected_state"] or actual.get("reward")!=previous["predicted_reward"] or
                    previous["predicted_terminal"]):
                self.blocked.add((decode_features(previous["state"]),previous["action"]))
                if self.recoveries>=self.max_recoveries:
                    self.stop="recovery_budget"
                    return Decision(None)
                self.recoveries+=1
        plan=best_plan(self.simulator,state,horizon=self.horizon,blocked=self.blocked)
        if plan is None:
            self.stop="no_supported_positive_terminal_plan"
            return Decision(None)
        edge=plan.edges[0]
        self.decisions.append(dict(before_hash=obs.digest,state=encode_features(state),action=edge.action,
                                   expected_state=encode_features(edge.consequence.state),
                                   predicted_reward=edge.consequence.reward,predicted_terminal=edge.consequence.terminal,
                                   plan=[e.action for e in plan.edges],confidence=plan.confidence))
        return Decision(Action(edge.action),"Replanned from current visual state")


class Curriculum:
    """Two-stage scheduling: observed intermediate subgoal, then full native task."""
    def __init__(self):
        self.level=1
        self.successes=0
        self.failures=0

    def observe(self,success):
        if type(success) is not bool:
            raise ValueError("Curriculum feedback must be boolean")
        if success:
            self.successes+=1
            self.failures=0
            if self.level==1 and self.successes>=ADVANCE_AFTER:
                self.level=2
                self.successes=0
        else:
            self.failures+=1
            self.successes=0
            if self.level==2 and self.failures>=FALL_BACK_AFTER:
                self.level=1
                self.failures=0
        return self.level


def _run(profile,seed,policy,*,level=2,mode):
    if level not in (1,2):
        raise ValueError("Invalid planning curriculum level")
    env=ReasoningRelay()
    try:
        env.reset(seed)
    except BaseException:
        env.close()
        raise
    result=run_episode(env,profile,policy,GOAL,mode=mode,max_steps=1 if level==1 else MAX_STEPS,
                       expected_capabilities=CAPS)
    path=profile.root/"sessions"/result.session
    events=[json.loads(line) for line in _read(path/"events.jsonl",MAX_LOG_BYTES).splitlines()]
    if not events or any(not isinstance(e,dict) for e in events) or any(e.get("event")=="session_error" for e in events):
        raise ValueError("Invalid planning recording")
    config=[e for e in events if e.get("event")=="configuration"]
    if (len(config)!=1 or config[0].get("mode")!=mode or config[0].get("learn") is not False or
            config[0].get("action_capabilities")!=CAPS.describe() or config[0].get("objective") is not None):
        raise ValueError("Planning recording scope differs")
    end=events[-1]
    if (end.get("event")!="session_end" or end.get("terminal") is not result.terminal or end.get("steps")!=result.steps
            or end.get("reward")!=result.reward or result.unknown_rewards):
        raise ValueError("Planning recording totals differ")
    actions=[e for e in events if e.get("event") in ("action_request","action_result")]
    if len(actions)!=2*result.steps:
        raise ValueError("Incomplete planning recording")
    actual=[]
    for i in range(result.steps):
        request,outcome=actions[2*i:2*i+2]
        before,after=request.get("before"),outcome.get("after")
        if (request.get("event")!="action_request" or outcome.get("event")!="action_result" or
                request.get("step")!=i or outcome.get("step")!=i or request.get("key") not in CAPS.keys or
                not isinstance(before,str) or not before.endswith(".png") or not isinstance(after,str) or not after.endswith(".png") or
                outcome.get("reward_source")!="native" or type(outcome.get("reward")) not in (int,float) or
                outcome["reward"] not in (-1,0,1) or type(outcome.get("terminal")) is not bool or
                outcome["terminal"]!=(i==result.steps-1 and result.terminal) or
                (i==0 and before[:-4]!=result.initial_frame) or i and actual[-1]["after_hash"]!=before[:-4]):
            raise ValueError("Planning recording action evidence differs")
        first=_frame(path,before,before[:-4])
        second=_frame(path,after,after[:-4])
        actual.append(dict(before_hash=before[:-4],after_hash=after[:-4],state=encode_features(features(first)),
                           next_state=encode_features(features(second)),action=request["key"],reward=outcome["reward"],
                           terminal=outcome["terminal"],reward_source="native"))
    if actual and sum(row["reward"] for row in actual)!=result.reward:
        raise ValueError("Planning native reward total differs")
    planned=policy.decisions if isinstance(policy,PlannerPolicy) else []
    if isinstance(policy,PlannerPolicy) and len(planned)!=len(actual):
        raise ValueError("Planning proposals differ from executed actions")
    mismatches=0
    for prediction,row in zip(planned,actual):
        if prediction["before_hash"]!=row["before_hash"] or prediction["state"]!=row["state"] or prediction["action"]!=row["action"]:
            raise ValueError("Planned action differs from actual action")
        mismatches+=(prediction["expected_state"]!=row["next_state"] or prediction["predicted_reward"]!=row["reward"] or
                     prediction["predicted_terminal"]!=row["terminal"])
    success=(bool(actual) and result.terminal and result.reward is not None and result.reward>0)
    if level==1:
        success=(len(actual)==1 and len(planned)==1 and mismatches==0 and actual[0]["reward"]>=0 and
                 (not actual[0]["terminal"] or actual[0]["reward"]>0))
    return dict(seed=seed,level=level,initial_frame=result.initial_frame,steps=result.steps,reward=result.reward,
                terminal=result.terminal,success=success,actual=actual,plans=planned,prediction_mismatches=mismatches,
                recoveries=policy.recoveries if isinstance(policy,PlannerPolicy) else 0,
                stop=policy.stop if isinstance(policy,PlannerPolicy) else None,http_requests=result.http_requests)


def _summary(rows):
    known=all(row["reward"] is not None for row in rows)
    return dict(episodes=len(rows),known_rewards=known,
                mean_reward=sum(row["reward"] for row in rows)/len(rows) if known else None,
                success_rate=sum(row["success"] for row in rows)/len(rows),
                mean_steps=sum(row["steps"] for row in rows)/len(rows),
                prediction_mismatches=sum(row["prediction_mismatches"] for row in rows),
                recoveries=sum(row["recoveries"] for row in rows))


def benchmark(simulator,split):
    if split not in ("development","holdout"):
        raise ValueError("Invalid planning evaluation split")
    results={"planner":[],"random":[]}
    with TemporaryDirectory(prefix="cv-play-planning-eval-") as root:
        profile=Profile(Path(root))
        profile.bind_environment(GAME)
        for i,seed in enumerate(SPLIT_SEEDS[split]):
            for name in (("planner","random") if i%2==0 else ("random","planner")):
                rng=random.Random(seed)
                policy=PlannerPolicy(simulator) if name=="planner" else SequencePolicy(tuple(rng.choice(CAPS.keys) for _ in range(MAX_STEPS)))
                results[name].append(_run(profile,seed,policy,mode="planning-"+split))
            if results["planner"][-1]["initial_frame"]!=results["random"][-1]["initial_frame"]:
                raise ValueError("Planning benchmark reset observations differ")
    summary={name:_summary(rows) for name,rows in results.items()}
    return dict(split=split,results=results,summary=summary)


def qualifies(report):
    a,b=report["summary"]["planner"],report["summary"]["random"]
    return (a["known_rewards"] and b["known_rewards"] and a["mean_reward"]>b["mean_reward"] and
            a["success_rate"]>b["success_rate"] and a["success_rate"]>=.875)


def scope():
    return dict(schema_version=1,game=GAME,capabilities=CAPS.describe(),planner="receding-horizon-v1",
                horizon=HORIZON,max_nodes=MAX_NODES,max_recoveries=MAX_RECOVERIES,
                advance_after=ADVANCE_AFTER,fall_back_after=FALL_BACK_AFTER,rounds=CURRICULUM_ROUNDS)


def train_planner(root,simulator_id):
    simulator,_,world=revalidate_development(root,simulator_id)
    curriculum=Curriculum()
    rows=[]
    with TemporaryDirectory(prefix="cv-play-planning-train-") as directory:
        profile=Profile(Path(directory))
        profile.bind_environment(GAME)
        for seed in SPLIT_SEEDS["train"]*CURRICULUM_ROUNDS:
            row=_run(profile,seed,PlannerPolicy(simulator),level=curriculum.level,mode="planning-train")
            row["next_level"]=curriculum.observe(row["success"])
            rows.append(row)
    development=benchmark(simulator,"development")
    if _row_frames(rows)&set(world["development_frames"]) or _report_frames(development)&set(world["train_frames"]):
        raise ValueError("Planning train/development frame overlap")
    accepted=curriculum.level==2 and qualifies(development)
    payload=dict(scope=scope(),simulator=simulator_id,curriculum=rows,final_level=curriculum.level,
                 development=development,accepted=accepted,native_policy_promotion=False)
    ident=ReasoningArtifacts(root).save("planning-v1",payload)
    return dict(artifact=ident,**payload,holdout_evaluated=False)


def _validate_row(row,seed,level,simulator,*,planned):
    if (not isinstance(row,dict) or row.get("seed")!=seed or type(row.get("level")) is not int or row["level"]!=level
            or type(row.get("success")) is not bool or type(row.get("terminal")) is not bool
            or type(row.get("steps")) is not int or not 0<=row["steps"]<=(1 if level==1 else MAX_STEPS)
            or not isinstance(row.get("initial_frame"),str) or not DIGEST.fullmatch(row["initial_frame"])
            or row.get("reward") is not None and (type(row["reward"]) not in (int,float) or not -MAX_STEPS<=row["reward"]<=MAX_STEPS)
            or not isinstance(row.get("actual"),list) or len(row["actual"])!=row["steps"] or
            not isinstance(row.get("plans"),list) or len(row["plans"]) not in (0,row["steps"])
            or type(row.get("prediction_mismatches")) is not int or not 0<=row["prediction_mismatches"]<=row["steps"]
            or type(row.get("recoveries")) is not int or not 0<=row["recoveries"]<=MAX_RECOVERIES or row.get("http_requests")!=0):
        raise ValueError("Invalid planning evidence row")
    if len(row["plans"])!=(row["steps"] if planned else 0):
        raise ValueError("Planning evidence arm differs")
    previous_hash=row["initial_frame"]
    previous_state=None
    mismatches=recoveries=0
    blocked=set()
    for i,actual in enumerate(row["actual"]):
        if (not isinstance(actual,dict) or set(actual)!={"before_hash","after_hash","state","next_state","action","reward","terminal","reward_source"} or
                actual["reward_source"]!="native" or type(actual["reward"]) not in (int,float) or
                actual["reward"] not in (-1,0,1) or type(actual["terminal"]) is not bool or
                actual["terminal"]!=(i==row["steps"]-1 and row["terminal"]) or actual["action"] not in CAPS.keys or
                any(not isinstance(actual[k],str) or not DIGEST.fullmatch(actual[k]) for k in ("before_hash","after_hash")) or
                actual["before_hash"]!=previous_hash):
            raise ValueError("Invalid planning native evidence")
        state=decode_features(actual["state"])
        successor=decode_features(actual["next_state"])
        if previous_state is not None and state!=previous_state:
            raise ValueError("Planning native state continuity differs")
        if planned:
            plan=best_plan(simulator,state,blocked=blocked)
            if plan is None:
                raise ValueError("Persisted plan is not supported by frozen graph")
            edge=plan.edges[0]
            expected=dict(before_hash=actual["before_hash"],state=actual["state"],action=edge.action,
                          expected_state=encode_features(edge.consequence.state),predicted_reward=edge.consequence.reward,
                          predicted_terminal=edge.consequence.terminal,plan=[e.action for e in plan.edges],confidence=plan.confidence)
            if row["plans"][i]!=expected or actual["action"]!=edge.action:
                raise ValueError("Persisted plan differs from frozen graph")
            mismatch=(edge.consequence.state!=successor or edge.consequence.reward!=actual["reward"] or
                      edge.consequence.terminal!=actual["terminal"])
            mismatches+=mismatch
            if mismatch and i<row["steps"]-1:
                if recoveries>=MAX_RECOVERIES:
                    raise ValueError("Persisted planning recovery exceeds budget")
                recoveries+=1
                blocked.add((state,edge.action))
        previous_hash=actual["after_hash"]
        previous_state=successor
    if row["steps"]:
        if sum(x["reward"] for x in row["actual"])!=row["reward"] or row["actual"][-1]["terminal"] is not row["terminal"]:
            raise ValueError("Planning evidence totals differ")
    elif row["reward"] is not None or row["terminal"]:
        raise ValueError("Planning zero-step totals differ")
    if row["prediction_mismatches"]!=mismatches:
        raise ValueError("Planning prediction mismatch count differs")
    # A final failed edge may be observed at the next decision, where planning
    # abstains before dispatching. Only that one additional recovery is possible.
    allowed_recoveries={recoveries}
    if (planned and row["steps"] and not row["terminal"] and row["steps"]<(1 if level==1 else MAX_STEPS)
            and mismatches>recoveries and recoveries<MAX_RECOVERIES):
        allowed_recoveries.add(recoveries+1)
    if row["recoveries"] not in allowed_recoveries:
        raise ValueError("Planning recovery count differs")
    expected=bool(row["actual"]) and row["terminal"] and row["reward"] is not None and row["reward"]>0
    if level==1:
        expected=(row["steps"]==1 and len(row["plans"])==1 and row["prediction_mismatches"]==0 and row["actual"][0]["reward"]>=0
                  and (not row["actual"][0]["terminal"] or row["actual"][0]["reward"]>0))
    if row["success"]!=expected:
        raise ValueError("Planning success differs from actual evidence")


def _validate_report(report,split,simulator):
    if not isinstance(report,dict) or set(report)!={"split","results","summary"} or report["split"]!=split or not isinstance(report["results"],dict) or set(report["results"])!={"planner","random"}:
        raise ValueError("Invalid planning benchmark")
    seeds=SPLIT_SEEDS[split]
    for name,rows in report["results"].items():
        if not isinstance(rows,list) or len(rows)!=len(seeds):
            raise ValueError("Incomplete planning benchmark")
        for seed,row in zip(seeds,rows):
            _validate_row(row,seed,2,simulator,planned=name=="planner")
            if len(row["plans"])!=(row["steps"] if name=="planner" else 0):
                raise ValueError("Planning benchmark arm differs")
    if any(a["initial_frame"]!=b["initial_frame"] for a,b in zip(report["results"]["planner"],report["results"]["random"])):
        raise ValueError("Planning paired frames differ")
    if report["summary"]!={name:_summary(rows) for name,rows in report["results"].items()}:
        raise ValueError("Planning benchmark metrics differ")


def load_planner(root,ident):
    payload=ReasoningArtifacts(root).load("planning-v1",ident)
    if (set(payload)!={"scope","simulator","curriculum","final_level","development","accepted","native_policy_promotion"} or
            payload["scope"]!=scope() or payload["native_policy_promotion"] is not False or type(payload["accepted"]) is not bool):
        raise ValueError("Planning artifact scope differs")
    simulator,sim_payload,world=load_simulator(root,payload["simulator"])
    if not sim_payload["accepted"]:
        raise ValueError("Planning simulator not validated")
    curriculum=Curriculum()
    rows=payload["curriculum"]
    seeds=SPLIT_SEEDS["train"]*CURRICULUM_ROUNDS
    if not isinstance(rows,list) or len(rows)!=len(seeds):
        raise ValueError("Incomplete planning curriculum")
    for seed,row in zip(seeds,rows):
        _validate_row(row,seed,curriculum.level,simulator,planned=True)
        if curriculum.observe(row["success"])!=row.get("next_level"):
            raise ValueError("Planning curriculum progression differs")
    _validate_report(payload["development"],"development",simulator)
    if _row_frames(rows)&set(world["development_frames"]) or _report_frames(payload["development"])&set(world["train_frames"]):
        raise ValueError("Planning train/development frame overlap")
    if payload["final_level"]!=curriculum.level or payload["accepted"]!=(curriculum.level==2 and qualifies(payload["development"])):
        raise ValueError("Planning acceptance differs")
    return simulator,payload


def _row_frames(rows):
    return {h for row in rows for h in [row["initial_frame"]]+[v for step in row["actual"] for v in (step["before_hash"],step["after_hash"])]}


def _report_frames(report):
    return set().union(*(_row_frames(rows) for rows in report["results"].values()))


def evaluate_planner(root,ident):
    simulator,payload=load_planner(root,ident)
    _,_,world=load_simulator(root,payload["simulator"])
    report=benchmark(simulator,"holdout")
    prior=set(world["train_frames"])|set(world["development_frames"])|_row_frames(payload["curriculum"])|_report_frames(payload["development"])
    overlap=len(prior&_report_frames(report))
    return dict(artifact=ident,simulator=payload["simulator"],scope=scope(),evaluation=report,
                validated=payload["accepted"] and qualifies(report) and overlap==0,holdout_frame_overlap=overlap,public_holdout=True,
                native_policy_promotion=False,recordings_retained=False)
