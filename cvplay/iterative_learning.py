"""Bounded iterative DQN using verified isolated offline rollouts."""
from hashlib import sha256
from pathlib import Path
import json
import random

import torch
from PIL import __version__ as pillow_version

from .algorithms import create_algorithm
from .batched_inference import collect_batched,infer_batch
from .benchmark_games import SPLIT_SEEDS
from .dqn import DQNTrainer,BATCH
from .dqn_resume import ResumeStore,checkpoint
from .learning_run import _gate
from .neural import validate_seed
from .neural_training import NeuralCheckpoints,ReadOnlyNeuralProfile,evaluate_neural,state_digest
from .parallel import collect_parallel,_verify,_ReadOnlyProfile,_episode_path,GAME,CAPS,MAX_WORKERS
from .replay import _episode,_read,MAX_LOG_BYTES
from .storage import Profile,canonical

MAX_ROUNDS=4
MAX_ROUND_EPISODES=16
MAX_ROUND_UPDATES=64
MAX_REPLAY=256
MAX_REPLAY_BYTES=64*1024*1024


def _limits(rounds,episodes,updates,workers,seed):
    validate_seed(seed)
    if (type(rounds) is not int or not 1<=rounds<=MAX_ROUNDS or
            type(episodes) is not int or not 4<=episodes<=MAX_ROUND_EPISODES or
            type(updates) is not int or not 1<=updates<=MAX_ROUND_UPDATES or
            type(workers) is not int or not 1<=workers<=min(episodes,MAX_WORKERS)):
        raise ValueError("Invalid iterative training budget")


def _rows(root,*,episodes,seed,policy=None,ident=None):
    """Re-open, validate manifest, independently replay native trajectories."""
    manifest=json.loads(_read(root/"manifest.json",MAX_LOG_BYTES))
    if (not isinstance(manifest,dict) or manifest.get("schema_version")!=1 or manifest.get("game")!=GAME or
            manifest.get("split")!="train" or manifest.get("promotion") is not False or
            manifest.get("shared_profile") is not False or
            not isinstance(manifest.get("episodes"),list) or len(manifest["episodes"])!=episodes):
        raise ValueError("Invalid iterative rollout manifest")
    if policy is None:
        if manifest.get("seed")!=seed or "checkpoint" in manifest:
            raise ValueError("Random rollout scope differs")
    elif (manifest.get("seed")!=0 or manifest.get("checkpoint")!=ident or
          manifest.get("model_sha256")!=state_digest(policy)):
        raise ValueError("Frozen rollout source differs")
    rng=random.Random(seed)
    transitions=[]
    sessions=set()
    for i,row in enumerate(manifest["episodes"]):
        expected=(i,SPLIT_SEEDS["train"][i%len(SPLIT_SEEDS["train"])],
                  rng.randrange(10**9) if policy is None else 0)
        if not isinstance(row,dict) or not {"index","seed","policy_seed","session"}<=set(row):
            raise ValueError("Invalid worker row")
        original={k:row[k] for k in ("index","seed","policy_seed","session")}
        scope,items,_=_episode(_ReadOnlyProfile(_episode_path(root,i)),row["session"])
        served=None
        if policy is not None:
            served=[(sha256(t.before).hexdigest(),infer_batch(policy,[t.before])[0]) for t in items]
        if (row["session"] in sessions or _verify(root,original,expected,served=served)!=row or
                scope["environment"]!=GAME or scope["capabilities"]!=CAPS.describe() or
                not 1<=len(items)<=2):
            raise ValueError("Iterative rollout evidence differs")
        sessions.add(row["session"])
        transitions.extend(items)
        if sum(len(t.before)+len(t.after) for t in transitions)>MAX_REPLAY_BYTES:
            raise ValueError("Worker replay byte budget exceeded")
    return transitions


def _digest(rows):
    return sha256(canonical([row.describe() for row in rows]).encode()).hexdigest()


def _collect_round(root,source,previous,episodes,workers,seed,device="cpu"):
    random_count=episodes if previous is None else episodes//2
    collect_parallel(root/"random",workers=min(workers,random_count),episodes=random_count,seed=seed)
    data=_rows(root/"random",episodes=random_count,seed=seed)
    if previous is not None:
        frozen_count=episodes-random_count
        collect_batched(root/"frozen",source,previous,workers=min(workers,frozen_count),
                        episodes=frozen_count,batch_size=min(workers,frozen_count),device=device)
        policy,_=NeuralCheckpoints(ReadOnlyNeuralProfile(source),GAME).load(previous,device=device)
        data+=_rows(root/"frozen",episodes=frozen_count,seed=0,policy=policy,ident=previous)
    return data


def train_iterative(root,*,rounds=2,episodes=8,updates=16,workers=2,seed=0):
    """One persistent learner, independent workers, development-only selection.

    CPU only. Random exploration remains present in each round. Each round
    trains on accumulated verified native replay and saves a durable optimizer
    boundary. Incomplete runs cannot be silently resumed or evaluated.
    """
    _limits(rounds,episodes,updates,workers,seed)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    source=root/"learner"
    profile=Profile(source)
    profile.bind_environment(GAME)
    policy=create_algorithm("neural-v1",keys=CAPS.keys,seed=seed,device="cpu")
    initial=state_digest(policy)
    trainer=DQNTrainer(policy)
    rng=random.Random(seed)
    rows=[]
    reports=[]
    previous=None
    store=NeuralCheckpoints(profile,GAME)
    for index in range(rounds):
        current=root/f"round-{index:02d}"
        current.mkdir()
        collected=_collect_round(current,source,previous,episodes,workers,(seed+index)%10**9)
        rows.extend(collected)
        if (len(rows)>MAX_REPLAY or sum(len(t.before)+len(t.after) for t in rows)>MAX_REPLAY_BYTES or
                len({(t.session,t.step) for t in rows})!=len(rows)):
            raise ValueError("Iterative replay capacity or identity differs")
        dataset=_digest(rows)
        resume=ResumeStore(current)
        before=resume.save(trainer,rng,dataset=dataset,cursor=trainer.updates)
        losses=[trainer.update(rng.sample(rows,min(BATCH,len(rows)))) for _ in range(updates)]
        boundary=resume.save(trainer,rng,dataset=dataset,cursor=trainer.updates,expected=before)
        _,restored,restored_rng=resume.load(dataset=dataset,expected_keys=CAPS.keys)
        if checkpoint(restored,restored_rng)!=checkpoint(trainer,rng):
            raise RuntimeError("Persisted learner state differs")
        metadata=dict(method="iterative-dqn-v1",seed=seed,device="cpu",
                      initial_state_sha256=initial,torch_version=str(torch.__version__),
                      pillow_version=pillow_version,round=index,updates=trainer.updates,
                      dataset_sha256=dataset,optimizer_checkpoint=boundary,
                      train_seeds=list(SPLIT_SEEDS["train"]),previous=previous)
        ident=store.save(policy,metadata)
        report=evaluate_neural(profile,GAME,ident,split="development",max_steps=2)
        frames={t.describe()[key] for t in rows for key in ("before","after")}
        if frames&{r["initial_frame"] for arm in report["results"].values() for r in arm}:
            raise ValueError("Iterative training/development frames overlap")
        reports.append(dict(round=index,checkpoint=ident,previous=previous,dataset_sha256=dataset,
                            optimizer_checkpoint=boundary,transitions=len(rows),updates=trainer.updates,
                            initial_loss=losses[0],final_loss=losses[-1],development=report))
        previous=ident
    eligible=[r for r in reports if _gate(r["development"],"development")]
    chosen=min(eligible,key=lambda r:(-r["development"]["summary"]["candidate"]["mean_reward"],
                                     r["development"]["summary"]["candidate"]["mean_steps"],r["round"])) if eligible else None
    payload=dict(schema_version=1,game=GAME,rounds=reports,seed=seed,episodes=episodes,updates=updates,
                 workers=workers,selected_checkpoint=chosen["checkpoint"] if chosen else None,
                 promotion=False,holdout_evaluated=False)
    raw=canonical(payload)
    if len(raw.encode())>MAX_LOG_BYTES:
        raise ValueError("Iterative report exceeds budget")
    temporary=root/"manifest.tmp"
    with temporary.open("x",encoding="utf-8") as file:
        file.write(raw)
    temporary.replace(root/"manifest.json")
    return payload
