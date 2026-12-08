"""Dedicated reserved actor-critic training and frozen paired evaluation."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import json
import random
import re

import torch
from PIL import __version__ as pillow_version

from .actor_benchmark import ActorChallenge,GAME,MAX_STEPS
from .actor_critic import ActorCriticTrainer,SamplingActor,GAMMA,GAE_LAMBDA,EXPLORATION,ENTROPY_WEIGHT
from .actions import capabilities_for
from .algorithms import create_algorithm
from .benchmark_games import SPLIT_SEEDS
from .engine import run_episode
from .neural import validate_seed,resolve_device
from .neural_training import NeuralCheckpoints,ReadOnlyNeuralProfile,evaluate_neural,state_digest
from .storage import Profile
from .replay import _recorded_terminals

GOAL="Complete the visible objective"
MAX_EPISODES=512
ROLLOUTS=4


def train_actor(root,*,episodes=512,seed=0,device="cpu"):
    if type(episodes) is not int or not 16<=episodes<=MAX_EPISODES:
        raise ValueError("Actor episodes must be 16–512")
    validate_seed(seed)
    resolve_device(device)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    profile=Profile(root)
    profile.bind_environment(GAME)
    caps=capabilities_for(ActorChallenge)
    policy=create_algorithm("actor-critic-v1",capabilities=caps,seed=seed,device=device)
    initial=state_digest(policy)
    # This fixture has informative immediate native rewards. The auxiliary
    # objective stabilizes action discovery without simulator labels.
    trainer=ActorCriticTrainer(policy,positive_aux=2.)
    rng=random.Random(seed)
    seeds=SPLIT_SEEDS["train"]
    trajectories=[]
    audit=[]
    metrics=None
    for index in range(episodes):
        episode_seed=seeds[index%len(seeds)]
        env=ActorChallenge()
        try:
            env.reset(episode_seed)
        except BaseException:
            env.close()
            raise
        sampler=SamplingActor(policy,rng)
        result=run_episode(env,profile,sampler,GOAL,learn=True,mode="train",
                           max_steps=MAX_STEPS,refresh_unchanged=True,expected_capabilities=caps)
        if (not result.terminal or result.unknown_rewards or result.reward is None or
                sampler.pending is not None or len(sampler.trials)!=result.steps):
            raise RuntimeError("Actor requires a complete native trajectory")
        expected=[(i,sha256(t.png).hexdigest(),policy.actions[t.action].key,t.reward,"native")
                  for i,t in enumerate(sampler.trials)]
        with closing(profile.connect()) as db:
            evidence=db.execute("SELECT step,before_hash,key,reward,reward_source FROM evidence WHERE session=? ORDER BY step LIMIT ?",
                                (result.session,MAX_STEPS+1)).fetchall()
        if evidence!=expected:
            raise ValueError("Actor feedback differs from recorded evidence")
        trajectories.append(tuple(sampler.trials))
        audit.append(dict(session=result.session,seed=episode_seed,steps=result.steps,reward=result.reward,
                          initial_frame=result.initial_frame))
        if len(trajectories)==ROLLOUTS or index==episodes-1:
            metrics=trainer.update(trajectories)
            trajectories.clear()
    training=dict(method="actor-critic-v1",seed=seed,device=device,initial_state_sha256=initial,
                  torch_version=str(torch.__version__),pillow_version=pillow_version,
                  training_seeds=list(seeds),episodes=audit,max_steps=MAX_STEPS,
                  gamma=GAMMA,gae_lambda=GAE_LAMBDA,exploration=EXPLORATION,entropy_weight=ENTROPY_WEIGHT,
                  positive_auxiliary_weight=2.,rollouts=ROLLOUTS,updates=trainer.updates,final_metrics=metrics)
    ident=NeuralCheckpoints(profile,GAME).save(policy,training)
    profile.set_setting("actor_manifest",dict(schema_version=1,checkpoint=ident,training_seeds=list(seeds),
                        episodes=episodes,max_steps=MAX_STEPS))
    return dict(checkpoint=ident,training=training,promotion=False,holdout_evaluated=False)


def evaluate_actor(root,ident,*,split="holdout",device="cpu"):
    if split not in ("development","holdout"):
        raise ValueError("Invalid actor evaluation split")
    profile=ReadOnlyNeuralProfile(root)
    with closing(profile.connect()) as db:
        row=db.execute("SELECT value FROM metadata WHERE key='actor_manifest' AND length(value)<=16384").fetchone()
    if row is None:
        raise ValueError("Actor evaluation requires a completed dedicated training profile")
    manifest=json.loads(row[0])
    _,training=NeuralCheckpoints(profile,GAME).load(ident,device=device)
    audit=training.get("episodes")
    seeds=SPLIT_SEEDS["train"]
    if (not isinstance(audit,list) or not 16<=len(audit)<=MAX_EPISODES or training.get("method")!="actor-critic-v1"
            or training.get("training_seeds")!=list(seeds) or
            manifest!=dict(schema_version=1,checkpoint=ident,training_seeds=list(seeds),episodes=len(audit),max_steps=MAX_STEPS)
            or any(not isinstance(item,dict) or item.get("seed")!=seeds[i%len(seeds)] for i,item in enumerate(audit))):
        raise ValueError("Actor training manifest differs")
    sessions=set()
    for item in audit:
        session,frame=item.get("session"),item.get("initial_frame")
        if (not isinstance(session,str) or not re.fullmatch(r"[a-f0-9]{32}",session) or session in sessions or
                not isinstance(frame,str) or not re.fullmatch(r"[a-f0-9]{64}",frame) or
                type(item.get("steps")) is not int or not 1<=item["steps"]<=MAX_STEPS or
                type(item.get("reward")) not in (int,float) or not -MAX_STEPS<=item["reward"]<=2):
            raise ValueError("Invalid actor session audit")
        sessions.add(session)
        with closing(profile.connect()) as db:
            rows=db.execute("SELECT step,before_hash,reward,reward_source FROM evidence WHERE session=? ORDER BY step LIMIT ?",(session,MAX_STEPS+1)).fetchall()
        terminal=_recorded_terminals(profile,session)
        if (len(rows)!=item["steps"] or len(terminal)!=len(rows) or not terminal[-1] or rows[0][1]!=frame or
                any(step!=i or source!="native" or reward is None for i,(step,_,reward,source) in enumerate(rows)) or
                sum(row[2] for row in rows)!=item["reward"]):
            raise ValueError("Actor audit differs from recorded native experience")
    report=evaluate_neural(profile,GAME,ident,split=split,max_steps=MAX_STEPS,device=device)
    frames={item["initial_frame"] for item in audit}
    evaluated={row["initial_frame"] for row in report["results"]["candidate"]}
    return dict(report,manifest=manifest,split_isolation_verified=True,
                initial_frame_overlap=len(frames&evaluated),public_holdout=True,
                parameterization="finite-action-bins-v1")
