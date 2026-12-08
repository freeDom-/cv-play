"""Bounded development-only neural algorithm and parameter selection."""
from hashlib import sha256
from pathlib import Path
import json
import random

import torch
from PIL import __version__ as pillow_version

from .algorithms import create_algorithm
from .benchmark_games import SPLIT_SEEDS
from .dqn import DQNTrainer,BATCH
from .neural import validate_seed,resolve_device
from .neural_training import NeuralCheckpoints,ReadOnlyNeuralProfile,evaluate_neural,state_digest
from .parallel import collect_parallel,_verify,_ReadOnlyProfile,_episode_path,GAME,CAPS,MAX_WORKERS
from .reasoning_artifacts import ReasoningArtifacts
from .replay import _episode,_read,MAX_LOG_BYTES
from .storage import Profile,canonical

EPISODES=64
UPDATES=96
CONFIGS=tuple(dict(algorithm=algorithm,learning_rate=lr,updates=UPDATES)
              for algorithm in ("positive-native-warmstart","dqn") for lr in (.001,.003))


def scope():
    return dict(schema_version=1,game=GAME,capabilities=CAPS.describe(),
                train_seeds=list(SPLIT_SEEDS["train"]),development_seeds=list(SPLIT_SEEDS["development"]),
                episodes=EPISODES,configs=list(CONFIGS),holdout_used_for_selection=False)


def _data(root,seed):
    root=Path(root)/"rollouts"
    manifest=json.loads(_read(root/"manifest.json",MAX_LOG_BYTES))
    if (not isinstance(manifest,dict) or manifest.get("schema_version")!=1 or manifest.get("game")!=GAME or
            manifest.get("split")!="train" or manifest.get("seed")!=seed or manifest.get("promotion") is not False or
            manifest.get("shared_profile") is not False or not isinstance(manifest.get("episodes"),list) or
            len(manifest["episodes"])!=EPISODES):
        raise ValueError("Tuning rollout manifest scope differs")
    rng=random.Random(seed)
    transitions=[]
    frames=set()
    sessions=set()
    for i,row in enumerate(manifest["episodes"]):
        expected=(i,SPLIT_SEEDS["train"][i%len(SPLIT_SEEDS["train"])],rng.randrange(10**9))
        if not isinstance(row,dict) or any(k not in row for k in ("index","seed","policy_seed","session")):
            raise ValueError("Invalid tuning rollout row")
        original={k:row[k] for k in ("index","seed","policy_seed","session")}
        if row["session"] in sessions or _verify(root,original,expected)!=row:
            raise ValueError("Tuning rollout evidence differs")
        sessions.add(row["session"])
        _,items,_=_episode(_ReadOnlyProfile(_episode_path(root,i)),row["session"])
        transitions.extend(items)
        frames.update(t.describe()[k] for t in items for k in ("before","after"))
    if not 1<=len(transitions)<=2*EPISODES:
        raise ValueError("Tuning replay budget exceeded")
    digest=sha256(canonical([t.describe() for t in transitions]).encode()).hexdigest()
    return transitions,digest,sorted(frames)


def _fit(policy,transitions,config,seed):
    rng=random.Random(seed)
    lr=config["learning_rate"]
    if config["algorithm"]=="positive-native-warmstart":
        positive=[(t.before,t.action) for t in transitions if t.reward>0]
        if not positive:
            raise ValueError("No positive native tuning examples")
        examples=rng.sample(positive,min(BATCH,len(positive)))
        result=policy.fit_actions(examples,epochs=UPDATES,learning_rate=lr)
        return dict(result,updates=UPDATES)
    if config["algorithm"]!="dqn":
        raise ValueError("Unsupported tuning algorithm")
    trainer=DQNTrainer(policy,learning_rate=lr)
    losses=[]
    for _ in range(UPDATES):
        losses.append(trainer.update(rng.sample(transitions,min(BATCH,len(transitions)))))
    return dict(updates=trainer.updates,initial_loss=losses[0],final_loss=losses[-1])


def _eligible(report):
    candidate=report["summary"]["candidate"]
    initial=report["summary"]["initial"]
    random_=report["summary"]["random"]
    return (report["initial_baseline_verified"] and candidate["terminal_rate"]==1 and
            candidate["mean_reward"] is not None and initial["mean_reward"] is not None and
            random_["mean_reward"] is not None and candidate["mean_reward"]>max(initial["mean_reward"],random_["mean_reward"]))


def _choose(rows):
    if not rows:
        raise ValueError("Missing tuning candidates")
    first=rows[0]["development"]
    for row in rows:
        report=row["development"]
        if report["split"]!="development" or report["seeds"]!=list(SPLIT_SEEDS["development"]) or report["max_steps"]!=2 or any(report["results"][arm]!=first["results"][arm] for arm in ("initial","random")):
            raise ValueError("Tuning paired baseline scope differs")
    eligible=[(i,row) for i,row in enumerate(rows) if _eligible(row["development"])]
    if not eligible:
        return None
    def score(item):
        i,row=item
        summary=row["development"]["summary"]["candidate"]
        return (-summary["mean_reward"],summary["mean_steps"],i)
    return min(eligible,key=score)[1]["checkpoint"]


def _initial_frames(report):
    return {row["initial_frame"] for arm in report["results"].values() for row in arm}


def train_tuning(root,*,workers=2,seed=0,device="cpu"):
    validate_seed(seed)
    resolve_device(device)
    if type(workers) is not int or not 1<=workers<=MAX_WORKERS:
        raise ValueError("Invalid tuning worker count")
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    profile=Profile(root)
    profile.bind_environment(GAME)
    collect_parallel(root/"rollouts",workers=workers,episodes=EPISODES,seed=seed)
    data,digest,frames=_data(root,seed)
    rows=[]
    checkpoints=NeuralCheckpoints(profile,GAME)
    for config in CONFIGS:
        policy=create_algorithm("neural-v1",keys=CAPS.keys,seed=seed,device=device)
        initial=state_digest(policy)
        metrics=_fit(policy,data,config,seed)
        _validate_metrics(metrics,config)
        training=dict(method="bounded-tuning-v1",config=config,seed=seed,device=device,data_sha256=digest,
                      initial_state_sha256=initial,torch_version=str(torch.__version__),pillow_version=pillow_version,
                      train_seeds=list(SPLIT_SEEDS["train"]),metrics=metrics)
        ident=checkpoints.save(policy,training)
        development=evaluate_neural(profile,GAME,ident,split="development",max_steps=2,device=device)
        if _initial_frames(development)&set(frames):
            raise ValueError("Tuning train/development initial frames overlap")
        rows.append(dict(config=config,checkpoint=ident,development=development))
    selected=_choose(rows)
    payload=dict(scope=scope(),seed=seed,device=device,data_sha256=digest,train_frames=frames,
                 candidates=rows,selected_checkpoint=selected,accepted=selected is not None,promotion=False)
    ident=ReasoningArtifacts(root).save("tuning-v1",payload)
    return dict(artifact=ident,**payload,holdout_evaluated=False)


def _validate_metrics(metrics,config):
    import math
    if not isinstance(metrics,dict) or type(metrics.get("updates")) is not int or metrics["updates"]!=UPDATES:
        raise ValueError("Tuning optimizer-step budget differs")
    if any(type(metrics.get(k)) not in (int,float) or not math.isfinite(metrics[k]) or metrics[k]<0 for k in ("initial_loss","final_loss")):
        raise ValueError("Invalid tuning loss metrics")
    if config["algorithm"]=="positive-native-warmstart" and (metrics.get("epochs")!=UPDATES or type(metrics.get("examples")) is not int or not 1<=metrics["examples"]<=BATCH or type(metrics.get("training_accuracy")) not in (int,float) or not 0<=metrics["training_accuracy"]<=1):
        raise ValueError("Invalid tuning warmstart metrics")


def evaluate_tuning(root,ident,*,device="cpu"):
    root=Path(root)
    profile=ReadOnlyNeuralProfile(root)
    payload=ReasoningArtifacts(root).load("tuning-v1",ident)
    if (set(payload)!={"scope","seed","device","data_sha256","train_frames","candidates","selected_checkpoint","accepted","promotion"} or
            payload["scope"]!=scope() or payload["device"]!=device or payload["promotion"] is not False or
            type(payload["accepted"]) is not bool or not isinstance(payload["candidates"],list) or len(payload["candidates"])!=len(CONFIGS)):
        raise ValueError("Tuning artifact scope or device differs")
    seed=validate_seed(payload["seed"])
    initial_digest=state_digest(create_algorithm("neural-v1",keys=CAPS.keys,seed=seed,device=device))
    _,digest,frames=_data(root,seed)
    if payload["data_sha256"]!=digest or payload["train_frames"]!=frames:
        raise ValueError("Tuning training data changed")
    rows=payload["candidates"]
    ids=set()
    dev_frames=set()
    for config,row in zip(CONFIGS,rows):
        if not isinstance(row,dict) or set(row)!={"config","checkpoint","development"} or row["config"]!=config or row["checkpoint"] in ids:
            raise ValueError("Tuning candidate scope differs")
        ids.add(row["checkpoint"])
        _,training=NeuralCheckpoints(profile,GAME).load(row["checkpoint"],device=device)
        if (training.get("method")!="bounded-tuning-v1" or training.get("config")!=config or training.get("seed")!=seed or
                training.get("device")!=device or training.get("data_sha256")!=digest or training.get("initial_state_sha256")!=initial_digest or
                training.get("train_seeds")!=list(SPLIT_SEEDS["train"]) or training.get("torch_version")!=str(torch.__version__) or
                training.get("pillow_version")!=pillow_version):
            raise ValueError("Tuning checkpoint lineage or runtime differs")
        _validate_metrics(training.get("metrics"),config)
        # Re-execute the pinned development benchmark before accepting persisted selection.
        fresh=evaluate_neural(profile,GAME,row["checkpoint"],split="development",max_steps=2,device=device)
        if fresh!=row["development"] or _initial_frames(fresh)&set(frames):
            raise ValueError("Tuning development evidence differs")
        dev_frames.update(_initial_frames(fresh))
    selected=_choose(rows)
    if payload["selected_checkpoint"]!=selected or payload["accepted"]!=(selected is not None):
        raise ValueError("Tuning selection differs from development gate")
    if selected is None:
        return dict(artifact=ident,validated=False,holdout_evaluated=False,reason="no-development-winner",promotion=False)
    report=evaluate_neural(profile,GAME,selected,split="holdout",max_steps=2,device=device)
    overlap=len(_initial_frames(report)&(set(frames)|dev_frames))
    return dict(artifact=ident,selected_checkpoint=selected,split="holdout",evaluation=report,
                holdout_initial_frame_overlap=overlap,validated=_eligible(report) and overlap==0,
                holdout_evaluated=True,public_holdout=True,promotion=False)
