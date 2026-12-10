"""Bounded DQN using recorded native transitions, no simulator-state inputs."""
from contextlib import closing
from pathlib import Path
import json
import random
import re

import torch
from torch import nn

from .actions import capabilities_for
from .algorithms import create_algorithm
from .benchmark_games import SPLIT_SEEDS
from .core import Action, Decision
from .engine import run_episode
from .neural import encode_png, validate_seed, resolve_device
from .neural_training import NeuralCheckpoints, ReadOnlyNeuralProfile, evaluate_neural, state_digest
from .neural_benchmark import NeuralChain
from .replay import ReplayStore, Transition
from .storage import Profile
from PIL import __version__ as pillow_version

GAME = "neural-chain"
GOAL = "Complete the visible objective"
GAMMA = .95
MAX_EPISODES = 128
MAX_STEPS = 2
TARGET_INTERVAL = 8
UPDATES_PER_EPISODE = 4
BATCH = 16


def bellman_targets(rewards,terminal,next_values,gamma=GAMMA):
    """Native terminal suppresses bootstrap; an external step limit does not."""
    if type(gamma) not in (int,float) or not 0<=gamma<=1:
        raise ValueError("Invalid discount")
    if (rewards.shape!=terminal.shape or rewards.shape!=next_values.shape or
            terminal.dtype!=torch.bool or not torch.isfinite(rewards).all().item() or
            not torch.isfinite(next_values).all().item()):
        raise ValueError("Invalid DQN target batch")
    return rewards+gamma*torch.where(terminal,torch.zeros_like(next_values),next_values)


class EpsilonPolicy:
    def __init__(self,policy,rng,epsilon):
        self.policy,self.rng,self.epsilon = policy,rng,epsilon

    def decide(self,obs,allowed_keys,history,goal):
        if tuple(allowed_keys)!=self.policy.keys:
            raise ValueError("DQN action scope changed")
        if self.rng.random()<self.epsilon:
            return Decision(Action(self.rng.choice(self.policy.keys)),"Seeded DQN exploration")
        return self.policy.decide(obs,allowed_keys,history,goal)


class DQNTrainer:
    def __init__(self,policy,*,learning_rate=.003):
        if type(learning_rate) not in (int,float) or not 0<learning_rate<=.01:
            raise ValueError("Invalid DQN learning rate")
        self.policy=policy
        self.target=create_algorithm("neural-v1",keys=policy.keys,seed=policy.seed,device=str(policy.device))
        self.target.network.load_state_dict(policy.network.state_dict())
        self.target.network.requires_grad_(False).eval()
        self.optimizer=torch.optim.Adam(policy.network.parameters(),lr=learning_rate)
        self.updates=0

    def _encode_pair(self, transition):
        return encode_png(transition.before), encode_png(transition.after)

    def update(self,transitions):
        if not isinstance(transitions,(list,tuple)) or not 1<=len(transitions)<=BATCH:
            raise ValueError("Invalid DQN batch")
        before,after,actions,rewards,terminal=[],[],[],[],[]
        for t in transitions:
            if (not isinstance(t,Transition) or t.reward_source!="native" or t.reward is None or
                    type(t.reward) not in (int,float) or not -1e6<=t.reward<=1e6 or
                    type(t.terminal) is not bool or t.action not in self.policy.keys):
                raise ValueError("Invalid native DQN transition")
            x_frame,y_frame=self._encode_pair(t)
            before.append(x_frame)
            after.append(y_frame)
            actions.append(self.policy.keys.index(t.action))
            rewards.append(t.reward)
            terminal.append(t.terminal)
        device=self.policy.device
        x=torch.stack(before).to(device)
        y=torch.stack(after).to(device)
        a=torch.tensor(actions,dtype=torch.long,device=device)
        r=torch.tensor(rewards,dtype=torch.float32,device=device)
        done=torch.tensor(terminal,dtype=torch.bool,device=device)
        self.policy.network.train()
        try:
            with torch.no_grad():
                target=bellman_targets(r,done,self.target.network(y).max(1).values)
            self.optimizer.zero_grad(set_to_none=True)
            estimate=self.policy.network(x).gather(1,a.unsqueeze(1)).squeeze(1)
            loss=nn.functional.smooth_l1_loss(estimate,target)
            if not torch.isfinite(loss).item():
                raise ValueError("Nonfinite DQN loss")
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.network.parameters(),1.,error_if_nonfinite=True)
            self.optimizer.step()
            self.updates+=1
            if self.updates%TARGET_INTERVAL==0:
                self.target.network.load_state_dict(self.policy.network.state_dict())
            return float(loss.detach().item())
        finally:
            self.policy.network.eval()


def train_dqn(root,*,episodes=80,seed=0,device="cpu"):
    if type(episodes) is not int or not 8<=episodes<=MAX_EPISODES:
        raise ValueError("DQN episodes must be 8–128")
    validate_seed(seed)
    resolve_device(device)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    profile=Profile(root)
    profile.bind_environment(GAME)
    caps=capabilities_for(NeuralChain)
    replay=ReplayStore(profile)
    policy=create_algorithm("neural-v1",keys=caps.keys,seed=seed,device=device)
    initial=state_digest(policy)
    trainer=DQNTrainer(policy)
    rng=random.Random(seed)
    seeds=SPLIT_SEEDS["train"]
    audit=[]
    training_sessions=set()
    losses=[]
    for index in range(episodes):
        episode_seed=seeds[index%len(seeds)]
        epsilon=max(.05,1.-index/max(1,episodes*.7))
        env=NeuralChain()
        try:
            env.reset(episode_seed)
        except BaseException:
            env.close()
            raise
        result=run_episode(env,profile,EpsilonPolicy(policy,rng,epsilon),GOAL,learn=True,mode="train",
                           max_steps=MAX_STEPS,refresh_unchanged=True,expected_capabilities=caps)
        if not result.terminal or result.unknown_rewards or result.reward is None:
            raise RuntimeError("DQN benchmark requires complete native trajectories")
        if not replay.ingest(result.session):
            raise RuntimeError("DQN replay session already imported")
        training_sessions.add(result.session)
        audit.append(dict(session=result.session,seed=episode_seed,steps=result.steps,reward=result.reward,
                          epsilon=epsilon,initial_frame=result.initial_frame))
        for _ in range(UPDATES_PER_EPISODE):
            batch=replay.sample(BATCH,rng.randrange(10**9))
            if batch:
                if any(t.session not in training_sessions for t in batch):
                    raise ValueError("Replay sample outside dedicated DQN run")
                losses.append(trainer.update(batch))
    training=dict(method="dqn-v1",seed=seed,device=device,initial_state_sha256=initial,
                  torch_version=str(torch.__version__),pillow_version=pillow_version,
                  training_seeds=list(seeds),episodes=audit,max_steps=MAX_STEPS,
                  gamma=GAMMA,target_interval=TARGET_INTERVAL,batch=BATCH,
                  updates=trainer.updates,updates_per_episode=UPDATES_PER_EPISODE,
                  final_loss=losses[-1] if losses else None)
    ident=NeuralCheckpoints(profile,GAME).save(policy,training)
    profile.set_setting("dqn_manifest",dict(schema_version=1,checkpoint=ident,training_seeds=list(seeds),
                        episodes=episodes,max_steps=MAX_STEPS))
    return dict(checkpoint=ident,training=training,promotion=False,holdout_evaluated=False)


def evaluate_dqn(root,ident,*,split="holdout",device="cpu"):
    if split not in ("development","holdout"):
        raise ValueError("Invalid DQN evaluation split")
    profile=ReadOnlyNeuralProfile(root)
    with closing(profile.connect()) as db:
        row=db.execute("SELECT value FROM metadata WHERE key='dqn_manifest' AND length(value)<=16384").fetchone()
    if row is None:
        raise ValueError("DQN requires a completed dedicated training profile")
    manifest=json.loads(row[0])
    _,training=NeuralCheckpoints(profile,GAME).load(ident,device=device)
    audit=training.get("episodes")
    if (not isinstance(manifest,dict) or not isinstance(audit,list) or not 8<=len(audit)<=MAX_EPISODES or
            training.get("method")!="dqn-v1" or training.get("training_seeds")!=list(SPLIT_SEEDS["train"]) or
            manifest!=dict(schema_version=1,checkpoint=ident,training_seeds=list(SPLIT_SEEDS["train"]),
                           episodes=len(audit),max_steps=MAX_STEPS) or
            any(not isinstance(item,dict) or item.get("seed")!=SPLIT_SEEDS["train"][i%len(SPLIT_SEEDS["train"])]
                for i,item in enumerate(audit))):
        raise ValueError("DQN training manifest or seed audit differs")
    sessions=set()
    for item in audit:
        session,frame=item.get("session"),item.get("initial_frame")
        if (not isinstance(session,str) or not re.fullmatch(r"[a-f0-9]{32}",session) or session in sessions or
                not isinstance(frame,str) or not re.fullmatch(r"[a-f0-9]{64}",frame) or
                type(item.get("steps")) is not int or not 1<=item["steps"]<=MAX_STEPS or
                type(item.get("reward")) not in (int,float) or item["reward"] not in (-1,1)):
            raise ValueError("Invalid DQN session audit")
        sessions.add(session)
        with closing(profile.connect()) as db:
            rows=db.execute("SELECT step,before_hash,reward,reward_source FROM evidence WHERE session=? ORDER BY step LIMIT ?",(session,MAX_STEPS+1)).fetchall()
        if (len(rows)!=item["steps"] or rows[0][1]!=frame or
                any(step!=i or source!="native" or reward is None for i,(step,_,reward,source) in enumerate(rows)) or
                sum(row[2] for row in rows)!=item["reward"]):
            raise ValueError("DQN audit differs from recorded native experience")
    report=evaluate_neural(profile,GAME,ident,split=split,max_steps=MAX_STEPS,device=device)
    frames={item["initial_frame"] for item in audit}
    evaluated={row["initial_frame"] for row in report["results"]["candidate"]}
    return dict(report,split_isolation_verified=True,initial_frame_overlap=len(frames&evaluated),
                public_holdout=True,manifest=manifest)
