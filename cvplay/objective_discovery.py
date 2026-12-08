"""Discover descriptive visual cues associated with native reward/termination.

Candidate construction and selection use train/development only. Scores are
empirical classification metrics, not calibrated causal probabilities.
"""
from pathlib import Path
import math

from .benchmark_games import SPLIT_SEEDS
from .perception import LABEL
from .reasoning_data import collect_split,dataset_digest,encode_features
from .reasoning_artifacts import ReasoningArtifacts,DIGEST
from .reasoning_game import GAME,CAPS

TARGETS=("positive_reward","negative_reward","terminal")
MODES=("appears","disappears","present")
MIN_SUPPORT=4
MIN_PRECISION=.9
MIN_RECALL=.9
MAX_CANDIDATES=288
MAX_SELECTED=3


def scope():
    return dict(schema_version=1,game=GAME,capabilities=CAPS.describe(),
                features="descriptor-count-v1",train_seeds=list(SPLIT_SEEDS["train"]),
                development_seeds=list(SPLIT_SEEDS["development"]))


def label(sample,target):
    if target=="positive_reward":
        return sample.reward>0
    if target=="negative_reward":
        return sample.reward<0
    if target=="terminal":
        return sample.terminal
    raise ValueError("Invalid objective target")


def parse_cue(raw):
    if not isinstance(raw,dict) or set(raw)!={"label","color","mode","count"}:
        raise ValueError("Invalid objective cue fields")
    name,color,mode,count=raw["label"],raw["color"],raw["mode"],raw["count"]
    if (not isinstance(name,str) or not LABEL.fullmatch(name) or mode not in MODES or type(count) is not int or not 1<=count<=32 or
            color is not None and (not isinstance(color,list) or len(color)!=3 or any(type(c) is not int or not 0<=c<=255 for c in color))):
        raise ValueError("Invalid objective cue")
    return name,tuple(color) if color is not None else None,mode,count


def predicts(cue,sample):
    name,color,mode,count=parse_cue(cue)
    a=next((n for l,c,n in sample.before if (l,c)==(name,color)),0)>=count
    b=next((n for l,c,n in sample.after if (l,c)==(name,color)),0)>=count
    return (not a and b) if mode=="appears" else (a and not b) if mode=="disappears" else b


def candidates(train):
    descriptors={}
    for sample in train:
        for name,color,count in sample.before+sample.after:
            descriptors[name,color]=max(count,descriptors.get((name,color),0))
    result=[]
    for (name,color),maximum in sorted(descriptors.items(),key=lambda kv:(kv[0][0],kv[0][1] or ())):
        for count in range(1,maximum+1):
            for mode in MODES:
                result.append(dict(label=name,color=list(color) if color is not None else None,mode=mode,count=count))
                if len(result)>MAX_CANDIDATES:
                    raise ValueError("Objective candidate budget exceeded")
    return result


def metrics(cues,samples,target):
    tp=fp=tn=fn=0
    for sample in samples:
        expected=label(sample,target)
        predicted=any(predicts(cue,sample) for cue in cues)
        if expected and predicted: tp+=1
        elif predicted: fp+=1
        elif expected: fn+=1
        else: tn+=1
    precision=tp/(tp+fp) if tp+fp else 0.
    recall=tp/(tp+fn) if tp+fn else 0.
    specificity=tn/(tn+fp) if tn+fp else 0.
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,precision=precision,recall=recall,specificity=specificity,
                balanced_accuracy=(recall+specificity)/2)


def qualifies(score):
    return (score["tp"]+score["fn"]>=MIN_SUPPORT and score["tn"]+score["fp"]>=MIN_SUPPORT and
            score["precision"]>=MIN_PRECISION and score["recall"]>=MIN_RECALL and score["specificity"]>=MIN_PRECISION)


def select_cues(train,development,target):
    # Rank by training-only incremental recall, requiring high precision.
    # The development set is only a final accept/reject gate.
    remaining=candidates(train)
    chosen=[]
    baseline=metrics([],train,target)
    while len(chosen)<MAX_SELECTED:
        ranked=[]
        for cue in remaining:
            score=metrics(chosen+[cue],train,target)
            if score["precision"]>=MIN_PRECISION and score["tp"]>baseline["tp"]:
                ranked.append((score["tp"],-score["fp"],cue,score))
        if not ranked:
            break
        _,_,cue,baseline=max(ranked,key=lambda item:(item[0],item[1]))
        chosen.append(cue)
        remaining.remove(cue)
        if qualifies(baseline):
            break
    dev=metrics(chosen,development,target)
    accepted=qualifies(baseline) and qualifies(dev)
    return dict(target=target,cues=chosen,training=baseline,development=dev,accepted=accepted,
                confidence_score=min(baseline["balanced_accuracy"],dev["balanced_accuracy"]),
                confidence_kind="empirical_balanced_accuracy_not_probability")


def discover_objectives(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    train=collect_split("train")
    development=collect_split("development")
    payload=dict(scope=scope(),train_sha256=dataset_digest(train),development_sha256=dataset_digest(development),
                 candidates=len(candidates(train)),objectives=[select_cues(train,development,target) for target in TARGETS],
                 native_authority=False,causal=False,promotion=False)
    ident=ReasoningArtifacts(root).save("objective-v1",payload)
    return dict(artifact=ident,**payload,holdout_evaluated=False)


def _validated(payload):
    if (not isinstance(payload,dict) or set(payload)!={"scope","train_sha256","development_sha256","candidates","objectives","native_authority","causal","promotion"}
            or payload["scope"]!=scope() or any(payload[k] is not False for k in ("native_authority","causal","promotion"))
            or any(not isinstance(payload[k],str) or not DIGEST.fullmatch(payload[k]) for k in ("train_sha256","development_sha256"))
            or type(payload["candidates"]) is not int or not 0<=payload["candidates"]<=MAX_CANDIDATES or
            not isinstance(payload["objectives"],list) or len(payload["objectives"])!=len(TARGETS)):
        raise ValueError("Invalid objective artifact scope")
    for row,target in zip(payload["objectives"],TARGETS):
        if (not isinstance(row,dict) or row.get("target")!=target or type(row.get("accepted")) is not bool or
                not isinstance(row.get("cues"),list) or len(row["cues"])>MAX_SELECTED):
            raise ValueError("Invalid objective candidate")
        for cue in row["cues"]:
            parse_cue(cue)
        for key in ("training","development"):
            score=row.get(key)
            if not isinstance(score,dict) or set(score)!={"tp","fp","tn","fn","precision","recall","specificity","balanced_accuracy"} or any(
                    type(score[k]) is not int or not 0<=score[k]<=128 for k in ("tp","fp","tn","fn")) or any(
                    type(score[k]) not in (int,float) or not 0<=score[k]<=1 for k in ("precision","recall","specificity","balanced_accuracy")):
                raise ValueError("Invalid objective metrics")
        if row["accepted"]!=(qualifies(row["training"]) and qualifies(row["development"])):
            raise ValueError("Objective acceptance differs")
    return payload


def evaluate_objectives(root,ident):
    payload=_validated(ReasoningArtifacts(root).load("objective-v1",ident))
    holdout=collect_split("holdout")
    results=[]
    for row in payload["objectives"]:
        if row["accepted"]:
            score=metrics(row["cues"],holdout,row["target"])
            results.append(dict(target=row["target"],metrics=score,validated=qualifies(score)))
    return dict(artifact=ident,scope=scope(),split="holdout",holdout_sha256=dataset_digest(holdout),
                results=results,public_holdout=True,native_authority=False,causal=False,promotion=False)
