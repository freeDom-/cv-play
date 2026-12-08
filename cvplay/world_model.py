"""Finite empirical visual world model, trained exclusively on native evidence."""
from collections import Counter,defaultdict
from dataclasses import dataclass
from pathlib import Path
import math

from .benchmark_games import SPLIT_SEEDS
from .perception import LABEL,MAX_OBJECTS
from .reasoning_data import Sample,collect_split,dataset_digest,encode_features,MAX_TRANSITIONS
from .reasoning_artifacts import ReasoningArtifacts,DIGEST
from .reasoning_game import GAME,CAPS,MAX_STEPS
from .objective_discovery import frame_hashes
from .replay import _action
from .storage import canonical

MAX_ENTRIES=128
MAX_OUTCOMES=16
MIN_SUPPORT=3
MIN_CONFIDENCE=.8
MIN_COVERAGE=.8
MIN_ACCURACY=.9


def scope():
    return dict(schema_version=1,game=GAME,capabilities=CAPS.describe(),
                features="descriptor-count-v1",model="empirical-transition-v1",
                train_seeds=list(SPLIT_SEEDS["train"]),development_seeds=list(SPLIT_SEEDS["development"]),
                min_support=MIN_SUPPORT,min_confidence=MIN_CONFIDENCE)


def decode_features(raw):
    if not isinstance(raw,list) or len(raw)>MAX_OBJECTS:
        raise ValueError("Invalid world state")
    result=[]
    for row in raw:
        if not isinstance(row,list) or len(row)!=3:
            raise ValueError("Invalid world descriptor")
        name,color,count=row
        if (not isinstance(name,str) or not LABEL.fullmatch(name) or type(count) is not int or not 1<=count<=MAX_OBJECTS or
                color is not None and (not isinstance(color,list) or len(color)!=3 or any(type(c) is not int or not 0<=c<=255 for c in color))):
            raise ValueError("Invalid world descriptor")
        result.append((name,tuple(color) if color is not None else None,count))
    if (sum(r[2] for r in result)>MAX_OBJECTS or len({(r[0],r[1]) for r in result})!=len(result) or
            result!=sorted(result,key=lambda r:(r[0],r[1] or ()))):
        raise ValueError("Noncanonical world state")
    return tuple(result)


@dataclass(frozen=True)
class Consequence:
    state: tuple
    reward: float
    terminal: bool

    def describe(self):
        return dict(state=encode_features(self.state),reward=self.reward,terminal=self.terminal)


def _parse_consequence(raw):
    if (not isinstance(raw,dict) or set(raw)!={"state","reward","terminal"} or
            type(raw["reward"]) not in (int,float) or not -1e6<=raw["reward"]<=1e6 or type(raw["terminal"]) is not bool):
        raise ValueError("Invalid world consequence")
    return Consequence(decode_features(raw["state"]),raw["reward"],raw["terminal"])


@dataclass(frozen=True)
class Estimate:
    consequence: Consequence | None
    support: int
    confidence: float
    distribution: tuple

    def describe(self):
        return dict(estimate=self.consequence.describe() if self.consequence is not None else None,
                    support=self.support,confidence=self.confidence,
                    distribution=[dict(outcome=outcome.describe(),count=count,probability=count/self.support)
                                  for outcome,count in self.distribution],
                    confidence_kind="empirical_frequency_not_calibrated_probability",
                    reward_source="predicted",native_authority=False)


class WorldModel:
    def __init__(self,rows):
        if not isinstance(rows,list) or not 1<=len(rows)<=MAX_ENTRIES:
            raise ValueError("Invalid world model entry count")
        table={}
        total=0
        for row in rows:
            if not isinstance(row,dict) or set(row)!={"state","action","outcomes"}:
                raise ValueError("Invalid world model entry")
            state=decode_features(row["state"])
            _action(row["action"],CAPS)
            key=state,row["action"]
            if key in table or not isinstance(row["outcomes"],list) or not 1<=len(row["outcomes"])<=MAX_OUTCOMES:
                raise ValueError("Duplicate or invalid world model entry")
            outcomes=[]
            for item in row["outcomes"]:
                if not isinstance(item,dict) or set(item)!={"outcome","count"} or type(item["count"]) is not int or not 1<=item["count"]<=MAX_TRANSITIONS:
                    raise ValueError("Invalid world outcome support")
                consequence=_parse_consequence(item["outcome"])
                outcomes.append((consequence,item["count"]))
                total+=item["count"]
            if len({c for c,_ in outcomes})!=len(outcomes) or total>MAX_TRANSITIONS:
                raise ValueError("Duplicate outcomes or world sample budget exceeded")
            if outcomes!=sorted(outcomes,key=lambda row:(-row[1],canonical(row[0].describe()))):
                raise ValueError("Noncanonical world outcome order")
            table[key]=tuple(outcomes)
        self._table=table
        if self.describe()!=rows:
            raise ValueError("Noncanonical world entry order")

    @classmethod
    def fit(cls,samples):
        if not isinstance(samples,(tuple,list)) or not 1<=len(samples)<=MAX_TRANSITIONS:
            raise ValueError("Invalid world training batch")
        counts=defaultdict(Counter)
        identities=set()
        for sample in samples:
            if (not isinstance(sample,Sample) or type(sample.seed) is not int or sample.seed not in SPLIT_SEEDS["train"] or
                    type(sample.step) is not int or not 0<=sample.step<MAX_STEPS or type(sample.sequence) is not tuple or
                    len(sample.sequence)!=sample.step+1 or sample.sequence[-1]!=sample.action or
                    any(key not in CAPS.keys for key in sample.sequence) or (sample.seed,sample.sequence) in identities or
                    any(not isinstance(h,str) or not DIGEST.fullmatch(h) for h in (sample.before_hash,sample.after_hash))):
                raise ValueError("Invalid or repeated world training sample")
            identities.add((sample.seed,sample.sequence))
            before=decode_features(encode_features(sample.before))
            after=_parse_consequence(dict(state=encode_features(sample.after),reward=sample.reward,terminal=sample.terminal))
            counts[before,sample.action][after]+=1
        rows=[]
        for (state,action),counter in counts.items():
            ordered=sorted(counter.items(),key=lambda row:(-row[1],canonical(row[0].describe())))
            rows.append(dict(state=encode_features(state),action=action,
                             outcomes=[dict(outcome=outcome.describe(),count=count) for outcome,count in ordered]))
        rows.sort(key=lambda row:(canonical(row["state"]),row["action"]))
        return cls(rows)

    def describe(self):
        rows=[dict(state=encode_features(state),action=action,
                   outcomes=[dict(outcome=outcome.describe(),count=count) for outcome,count in outcomes])
              for (state,action),outcomes in self._table.items()]
        return sorted(rows,key=lambda row:(canonical(row["state"]),row["action"]))

    def predict(self,state,action):
        state=decode_features(encode_features(state))
        _action(action,CAPS)
        outcomes=self._table.get((state,action),())
        support=sum(count for _,count in outcomes)
        confidence=outcomes[0][1]/support if support else 0.
        chosen=outcomes[0][0] if support>=MIN_SUPPORT and confidence>=MIN_CONFIDENCE else None
        return Estimate(chosen,support,confidence,outcomes)


def _summarize(n,p,correct,state_correct,reward_correct,terminal_correct,confidence_sum,reward_error):
    return dict(samples=n,predicted=p,abstained=n-p,correct=correct,state_correct=state_correct,
                reward_correct=reward_correct,terminal_correct=terminal_correct,coverage=p/n,
                joint_accuracy=correct/p if p else None,state_accuracy=state_correct/p if p else None,
                reward_accuracy=reward_correct/p if p else None,terminal_accuracy=terminal_correct/p if p else None,
                mean_confidence=confidence_sum/p if p else None,reward_mae=reward_error/p if p else None)


def score_model(model,samples):
    if not samples or len(samples)>MAX_TRANSITIONS:
        raise ValueError("Invalid world evaluation batch")
    predictions=correct=state_correct=reward_correct=terminal_correct=0
    confidence_sum=0.
    reward_error=0.
    for sample in samples:
        estimate=model.predict(sample.before,sample.action)
        if estimate.consequence is None:
            continue
        predictions+=1
        confidence_sum+=estimate.confidence
        expected=Consequence(sample.after,sample.reward,sample.terminal)
        actual=estimate.consequence
        correct+=actual==expected
        state_correct+=actual.state==expected.state
        reward_correct+=actual.reward==expected.reward
        terminal_correct+=actual.terminal==expected.terminal
        reward_error+=abs(actual.reward-expected.reward)
    n=len(samples)
    return _summarize(n,predictions,correct,state_correct,reward_correct,terminal_correct,confidence_sum,reward_error)


def score_training_counts(model):
    """Derive training scores from the canonical frozen empirical table."""
    n=p=correct=state_correct=reward_correct=terminal_correct=0
    confidence_sum=reward_error=0.
    for (state,key),outcomes in model._table.items():
        estimate=model.predict(state,key)
        n+=estimate.support
        if estimate.consequence is None:
            continue
        actual=estimate.consequence
        for expected,count in outcomes:
            p+=count
            correct+=count*(actual==expected)
            state_correct+=count*(actual.state==expected.state)
            reward_correct+=count*(actual.reward==expected.reward)
            terminal_correct+=count*(actual.terminal==expected.terminal)
            confidence_sum+=count*estimate.confidence
            reward_error+=count*abs(actual.reward-expected.reward)
    return _summarize(n,p,correct,state_correct,reward_correct,terminal_correct,confidence_sum,reward_error)



def qualifies(metrics):
    return metrics["coverage"]>=MIN_COVERAGE and metrics["joint_accuracy"] is not None and metrics["joint_accuracy"]>=MIN_ACCURACY


def train_world(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    train=collect_split("train")
    development=collect_split("development")
    train_frames,dev_frames=frame_hashes(train),frame_hashes(development)
    if set(train_frames)&set(dev_frames):
        raise ValueError("World model training and development frames overlap")
    model=WorldModel.fit(train)
    training=score_training_counts(model)
    validation=score_model(model,development)
    payload=dict(scope=scope(),rows=model.describe(),train_sha256=dataset_digest(train),development_sha256=dataset_digest(development),
                 train_frames=train_frames,development_frames=dev_frames,
                 training=training,development=validation,accepted=qualifies(training) and qualifies(validation),
                 start_states=[encode_features(state) for state in sorted({s.before for s in train if s.step==0},key=lambda state:canonical(encode_features(state)))],
                 native_authority=False,promotion=False)
    ident=ReasoningArtifacts(root).save("world-v1",payload)
    return dict(artifact=ident,**payload,holdout_evaluated=False)


def _validate_metrics(score):
    required={"samples","predicted","abstained","correct","state_correct","reward_correct","terminal_correct","coverage",
              "joint_accuracy","state_accuracy","reward_accuracy","terminal_accuracy","mean_confidence","reward_mae"}
    if not isinstance(score,dict) or set(score)!=required:
        raise ValueError("Invalid world metrics schema")
    n,p=score["samples"],score["predicted"]
    if (type(n) is not int or not 1<=n<=MAX_TRANSITIONS or type(p) is not int or not 0<=p<=n or
            type(score["abstained"]) is not int or score["abstained"]!=n-p or score["coverage"]!=p/n):
        raise ValueError("Invalid world coverage")
    for count,rate in (("correct","joint_accuracy"),("state_correct","state_accuracy"),
                       ("reward_correct","reward_accuracy"),("terminal_correct","terminal_accuracy")):
        v=score[count]
        if type(v) is not int or not 0<=v<=p or score[rate]!=(v/p if p else None):
            raise ValueError("Invalid world accuracy")
    if score["correct"]>min(score[k] for k in ("state_correct","reward_correct","terminal_correct")):
        raise ValueError("Joint correctness exceeds component counts")
    for k,limit in (("mean_confidence",1),("reward_mae",2e6)):
        v=score[k]
        if (p and (type(v) not in (int,float) or not 0<=v<=limit)) or (not p and v is not None):
            raise ValueError("Invalid world confidence/error")


def load_world(root,ident):
    payload=ReasoningArtifacts(root).load("world-v1",ident)
    if (set(payload)!={"scope","rows","train_sha256","development_sha256","train_frames","development_frames",
                       "training","development","accepted","start_states","native_authority","promotion"}
            or payload["scope"]!=scope() or payload["native_authority"] is not False or payload["promotion"] is not False
            or type(payload["accepted"]) is not bool or any(not isinstance(payload[k],str) or not DIGEST.fullmatch(payload[k])
                                                            for k in ("train_sha256","development_sha256"))):
        raise ValueError("World artifact scope differs")
    model=WorldModel(payload["rows"])
    for split,metric in (("train","training"),("development","development")):
        _validate_metrics(payload[metric])
        frames=payload[split+"_frames"]
        if (not isinstance(frames,list) or not 1<=len(frames)<=2*payload[metric]["samples"] or
                any(not isinstance(h,str) or not DIGEST.fullmatch(h) for h in frames) or frames!=sorted(set(frames))):
            raise ValueError("Invalid world frame manifest")
    if payload["training"]!=score_training_counts(model):
        raise ValueError("World training metrics differ from frozen counts")
    if (set(payload["train_frames"])&set(payload["development_frames"]) or
            sum(o["count"] for row in payload["rows"] for o in row["outcomes"])!=payload["training"]["samples"] or
            payload["accepted"]!=(qualifies(payload["training"]) and qualifies(payload["development"]))):
        raise ValueError("World artifact validation differs")
    starts=payload["start_states"]
    if not isinstance(starts,list) or not 1<=len(starts)<=MAX_ENTRIES:
        raise ValueError("Invalid world start states")
    states=[decode_features(s) for s in starts]
    if states!=sorted(set(states),key=lambda state:canonical(encode_features(state))) or any(not any((s,key) in model._table for key in CAPS.keys) for s in states):
        raise ValueError("Unknown or duplicate world start state")
    return model,payload


def evaluate_world(root,ident):
    model,payload=load_world(root,ident)
    holdout=collect_split("holdout")
    overlap=len(set(frame_hashes(holdout))&(set(payload["train_frames"])|set(payload["development_frames"])))
    score=score_model(model,holdout)
    return dict(artifact=ident,scope=scope(),split="holdout",holdout_sha256=dataset_digest(holdout),metrics=score,
                holdout_frame_overlap=overlap,
                confidence_accuracy_gap=(abs(score["mean_confidence"]-score["joint_accuracy"]) if score["predicted"] else None),
                validated=payload["accepted"] and qualifies(score) and overlap==0,
                public_holdout=True,native_authority=False,promotion=False)
