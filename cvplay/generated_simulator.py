"""Generate a bounded declarative simulator from a learned world model.

This graph interpreter is deliberately NOT the Environment protocol: it has
no observe/act methods, no native Outcome objects, and no input or code loader.
"""
from dataclasses import dataclass
from pathlib import Path

from .benchmark_games import SPLIT_SEEDS
from .reasoning_data import Sample,collect_split,dataset_digest,encode_features,MAX_TRANSITIONS
from .reasoning_artifacts import ReasoningArtifacts,DIGEST
from .reasoning_game import GAME,CAPS,MAX_STEPS
from .world_model import load_world,decode_features,MAX_ENTRIES,MIN_SUPPORT,MIN_CONFIDENCE,Consequence
from .objective_discovery import frame_hashes
from .replay import _action
from .storage import canonical

MAX_ROLLOUT=16
MIN_COVERAGE=.8
MIN_ACCURACY=.9


def scope():
    return dict(schema_version=1,game=GAME,capabilities=CAPS.describe(),
                features="descriptor-count-v1",interpreter="finite-graph-v1",
                max_rollout=MAX_ROLLOUT)


@dataclass(frozen=True)
class Edge:
    source: tuple
    action: str
    consequence: Consequence
    support: int
    confidence: float

    def describe(self):
        return dict(state=encode_features(self.source),action=self.action,
                    outcome=self.consequence.describe(),support=self.support,confidence=self.confidence)


class Simulator:
    def __init__(self,rows,starts):
        from .world_model import _parse_consequence
        if not isinstance(rows,list) or not 1<=len(rows)<=MAX_ENTRIES or not isinstance(starts,list) or not 1<=len(starts)<=MAX_ENTRIES:
            raise ValueError("Invalid generated simulator graph")
        self.starts=tuple(decode_features(raw) for raw in starts)
        if list(self.starts)!=sorted(set(self.starts),key=lambda state:canonical(encode_features(state))):
            raise ValueError("Invalid generated simulator starts")
        self._edges={}
        for row in rows:
            if (not isinstance(row,dict) or set(row)!={"state","action","outcome","support","confidence"} or
                    type(row["support"]) is not int or not MIN_SUPPORT<=row["support"]<=MAX_TRANSITIONS or
                    type(row["confidence"]) not in (int,float) or not MIN_CONFIDENCE<=row["confidence"]<=1):
                raise ValueError("Invalid generated simulator edge")
            state=decode_features(row["state"])
            _action(row["action"],CAPS)
            edge=Edge(state,row["action"],_parse_consequence(row["outcome"]),row["support"],row["confidence"])
            key=state,edge.action
            if key in self._edges:
                raise ValueError("Duplicate generated simulator edge")
            self._edges[key]=edge
        if self.describe()!=rows:
            raise ValueError("Noncanonical simulator graph")
        if any(not any((start,key) in self._edges for key in CAPS.keys) for start in self.starts):
            raise ValueError("Simulator start lacks a supported transition")
        reachable=set(self.starts)
        queue=list(self.starts)
        while queue:
            state=queue.pop()
            for key in CAPS.keys:
                edge=self._edges.get((state,key))
                if edge is not None and not edge.consequence.terminal and edge.consequence.state not in reachable:
                    reachable.add(edge.consequence.state)
                    queue.append(edge.consequence.state)
        if any(state not in reachable for state,_ in self._edges):
            raise ValueError("Unreachable simulator edge")

    @classmethod
    def from_model(cls,model,payload):
        # Reachability is discovered from observed starts and supported edges.
        starts=payload["start_states"]
        seen={decode_features(raw) for raw in starts}
        queue=list(sorted(seen,key=lambda state:canonical(encode_features(state))))
        edges=[]
        while queue:
            state=queue.pop(0)
            for key in CAPS.keys:
                estimate=model.predict(state,key)
                if estimate.consequence is None:
                    continue
                edge=Edge(state,key,estimate.consequence,estimate.support,estimate.confidence)
                edges.append(edge.describe())
                if len(edges)>MAX_ENTRIES:
                    raise ValueError("Generated simulator exceeds edge budget")
                successor=edge.consequence.state
                if not edge.consequence.terminal and successor not in seen:
                    seen.add(successor)
                    queue.append(successor)
        edges.sort(key=lambda row:(canonical(row["state"]),row["action"]))
        return cls(edges,starts)

    def describe(self):
        return sorted((edge.describe() for edge in self._edges.values()),key=lambda row:(canonical(row["state"]),row["action"]))

    def transition(self,state,key):
        state=decode_features(encode_features(state))
        _action(key,CAPS)
        return self._edges.get((state,key))

    def rollout(self,state,actions):
        if not isinstance(actions,(list,tuple)) or not 1<=len(actions)<=MAX_ROLLOUT:
            raise ValueError("Invalid simulated rollout budget")
        for key in actions:
            _action(key,CAPS)
        state=decode_features(encode_features(state))
        total=0.
        steps=[]
        stop="action_budget"
        for key in actions:
            edge=self.transition(state,key)
            if edge is None:
                stop="unsupported"
                break
            outcome=edge.consequence
            steps.append(dict(action=key,**outcome.describe(),confidence=edge.confidence,
                              reward_source="simulated"))
            total+=outcome.reward
            state=outcome.state
            if outcome.terminal:
                stop="predicted_terminal"
                break
        return dict(steps=steps,stop=stop,simulated_return=total,
                    simulated_terminal=stop=="predicted_terminal",native_authority=False)


def validate_simulator(simulator,samples):
    if not isinstance(samples,(tuple,list)) or not samples or len(samples)>MAX_TRANSITIONS or any(not isinstance(s,Sample) for s in samples):
        raise ValueError("Invalid simulator validation sample count")
    seeds={sample.seed for sample in samples}
    if not any(seeds<=set(values) for values in SPLIT_SEEDS.values()):
        raise ValueError("Simulator validation mixes reserved splits")
    for sample in samples:
        if (type(sample.seed) is not int or type(sample.step) is not int or not 0<=sample.step<MAX_STEPS or
                type(sample.sequence) is not tuple or len(sample.sequence)!=sample.step+1 or sample.sequence[-1]!=sample.action or
                any(key not in CAPS.keys for key in sample.sequence) or type(sample.terminal) is not bool or
                type(sample.reward) not in (int,float) or not -1e6<=sample.reward<=1e6 or
                any(not isinstance(h,str) or not DIGEST.fullmatch(h) for h in (sample.before_hash,sample.after_hash))):
            raise ValueError("Invalid simulator validation sample")
    indexed={(sample.seed,sample.sequence):sample for sample in samples}
    if len(indexed)!=len(samples):
        raise ValueError("Duplicate simulator validation sample")
    predicted=correct=0
    terminal_trajectories=complete=trajectory_correct=0
    for sample in samples:
        edge=simulator.transition(sample.before,sample.action)
        if edge is not None:
            predicted+=1
            correct+=edge.consequence==Consequence(sample.after,sample.reward,sample.terminal)
        if not sample.terminal:
            continue
        terminal_trajectories+=1
        expected=[indexed.get((sample.seed,sample.sequence[:i+1])) for i in range(len(sample.sequence))]
        if (any(item is None for item in expected) or any(item.terminal for item in expected[:-1]) or
                any(a.after!=b.before or a.after_hash!=b.before_hash for a,b in zip(expected,expected[1:]))):
            raise ValueError("Simulator validation trajectory continuity differs")
        rollout=simulator.rollout(expected[0].before,sample.sequence)
        steps=rollout["steps"]
        matched=rollout["simulated_terminal"] and len(steps)==len(expected)
        complete+=matched
        trajectory_correct+=matched and all(
            step["state"]==encode_features(native.after) and step["reward"]==native.reward and step["terminal"]==native.terminal
            for step,native in zip(steps,expected))
    n=len(samples)
    if not terminal_trajectories:
        raise ValueError("Simulator validation requires complete trajectories")
    return dict(samples=n,predicted=predicted,correct=correct,coverage=predicted/n,
                joint_accuracy=correct/predicted if predicted else None,trajectories=terminal_trajectories,
                complete=complete,trajectory_correct=trajectory_correct,
                trajectory_accuracy=trajectory_correct/terminal_trajectories)


def qualifies(metrics):
    return (metrics["coverage"]>=MIN_COVERAGE and metrics["joint_accuracy"] is not None and
            metrics["joint_accuracy"]>=MIN_ACCURACY and metrics["trajectory_accuracy"]>=MIN_ACCURACY)


def generate_simulator(root,world_id):
    model,world=load_world(root,world_id)
    if not world["accepted"]:
        raise ValueError("World model did not pass development gate")
    simulator=Simulator.from_model(model,world)
    development=collect_split("development")
    if dataset_digest(development)!=world["development_sha256"] or frame_hashes(development)!=world["development_frames"]:
        raise ValueError("Simulator development observations differ from world validation scope")
    metrics=validate_simulator(simulator,development)
    payload=dict(scope=scope(),world=world_id,edges=simulator.describe(),start_states=world["start_states"],
                 development_sha256=dataset_digest(development),development=metrics,accepted=qualifies(metrics),
                 development_reused_for_model_gate=True,native_authority=False,promotion=False)
    ident=ReasoningArtifacts(root).save("simulator-v1",payload)
    return dict(artifact=ident,**payload,holdout_evaluated=False)


def _validate_metrics(metrics):
    if not isinstance(metrics,dict) or set(metrics)!={"samples","predicted","correct","coverage","joint_accuracy",
                                                   "trajectories","complete","trajectory_correct","trajectory_accuracy"}:
        raise ValueError("Invalid simulator metrics")
    n,p,c,t,complete,tc=(metrics[k] for k in ("samples","predicted","correct","trajectories","complete","trajectory_correct"))
    if (any(type(v) is not int for v in (n,p,c,t,complete,tc)) or not 1<=n<=MAX_TRANSITIONS or
            not 0<=c<=p<=n or not 1<=t<=n or not 0<=tc<=complete<=t or
            metrics["coverage"]!=p/n or metrics["joint_accuracy"]!=(c/p if p else None) or
            metrics["trajectory_accuracy"]!=tc/t):
        raise ValueError("Simulator metrics differ from counts")


def load_simulator(root,ident):
    payload=ReasoningArtifacts(root).load("simulator-v1",ident)
    if (set(payload)!={"scope","world","edges","start_states","development_sha256","development","accepted",
                       "development_reused_for_model_gate","native_authority","promotion"} or payload["scope"]!=scope()
            or payload["native_authority"] is not False or payload["promotion"] is not False or
            payload["development_reused_for_model_gate"] is not True or type(payload["accepted"]) is not bool):
        raise ValueError("Simulator artifact scope differs")
    model,world=load_world(root,payload["world"])
    if not world["accepted"] or payload["development_sha256"]!=world["development_sha256"]:
        raise ValueError("Simulator world lineage differs")
    simulator=Simulator(payload["edges"],payload["start_states"])
    expected=Simulator.from_model(model,world)
    if simulator.describe()!=expected.describe() or simulator.starts!=expected.starts:
        raise ValueError("Generated graph differs from frozen world model")
    _validate_metrics(payload["development"])
    if payload["accepted"]!=qualifies(payload["development"]) or payload["development"]["samples"]!=world["development"]["samples"]:
        raise ValueError("Simulator acceptance differs")
    return simulator,payload,world


def revalidate_development(root,ident):
    simulator,payload,world=load_simulator(root,ident)
    development=collect_split("development")
    metrics=validate_simulator(simulator,development)
    if (dataset_digest(development)!=payload["development_sha256"] or frame_hashes(development)!=world["development_frames"] or
            metrics!=payload["development"] or not payload["accepted"] or not qualifies(metrics)):
        raise ValueError("Fresh simulator development gate failed")
    return simulator,payload,world


def evaluate_simulator(root,ident):
    simulator,payload,world=load_simulator(root,ident)
    holdout=collect_split("holdout")
    overlap=len(set(frame_hashes(holdout))&(set(world["train_frames"])|set(world["development_frames"])))
    metrics=validate_simulator(simulator,holdout)
    return dict(artifact=ident,world=payload["world"],scope=scope(),split="holdout",metrics=metrics,
                holdout_sha256=dataset_digest(holdout),holdout_frame_overlap=overlap,
                validated=payload["accepted"] and qualifies(metrics) and overlap==0,
                public_holdout=True,native_authority=False,promotion=False)
