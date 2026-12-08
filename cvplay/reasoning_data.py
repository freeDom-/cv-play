"""Collect native-labeled pixel features through the existing offline broker.

Only a reserved synthetic fixture is supported. Split collection is explicit;
callers may not infer native outcomes from screenshots or simulated predictions.
"""
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from .benchmark_games import SPLIT_SEEDS
from .core import Action,Decision,Observation
from .engine import run_episode
from .perception import LocalPerception
from .reasoning_game import ReasoningRelay,GAME,CAPS,MAX_STEPS
from .replay import _frame,_read,MAX_LOG_BYTES,_action
from .storage import Profile,canonical
from .tracking import state_features

MAX_TRANSITIONS=128
MAX_FEATURE_BYTES=2*1024*1024
GOAL="Explore the visible game"


@dataclass(frozen=True)
class Sample:
    seed: int
    sequence: tuple[str,...]
    step: int
    before: tuple
    after: tuple
    before_hash: str
    after_hash: str
    action: str
    reward: float
    terminal: bool

    def describe(self):
        return dict(seed=self.seed,sequence=list(self.sequence),step=self.step,
                    before=encode_features(self.before),after=encode_features(self.after),
                    before_hash=self.before_hash,after_hash=self.after_hash,
                    action=self.action,reward=self.reward,terminal=self.terminal,
                    reward_source="native")


def encode_features(features):
    return [[label,list(color) if color is not None else None,count] for label,color,count in features]


def features(png):
    return state_features(LocalPerception().perceive(Observation(png,0)))


def dataset_digest(samples):
    return sha256(canonical([s.describe() for s in samples]).encode()).hexdigest()


class SequencePolicy:
    def __init__(self,sequence):
        self.sequence=iter(sequence)

    def decide(self,obs,allowed_keys,history,goal):
        if tuple(allowed_keys)!=CAPS.keys:
            raise ValueError("Reasoning action scope changed")
        key=next(self.sequence,None)
        return Decision(Action(key) if key else None)


def _samples(profile,result,seed,sequence,split):
    path=profile.root/"sessions"/result.session
    events=[json.loads(line) for line in _read(path/"events.jsonl",MAX_LOG_BYTES).splitlines()]
    if not events or any(not isinstance(e,dict) for e in events) or any(e.get("event")=="session_error" for e in events):
        raise ValueError("Invalid reasoning recording")
    config=[e for e in events if e.get("event")=="configuration"]
    if (len(config)!=1 or config[0].get("mode")!="reasoning-"+split or config[0].get("learn") is not True
            or config[0].get("action_capabilities")!=CAPS.describe() or config[0].get("objective") is not None
            or config[0].get("temporal_samples")):
        raise ValueError("Reasoning recording scope differs")
    if (events[-1].get("event")!="session_end" or events[-1].get("terminal") is not True or
            not result.terminal or result.unknown_rewards or not 1<=result.steps<=MAX_STEPS or
            events[-1].get("steps")!=result.steps):
        raise ValueError("Reasoning requires complete native trajectories")
    actions=[e for e in events if e.get("event") in ("action_request","action_result")]
    with closing(profile.connect()) as db:
        rows=db.execute("SELECT step,before_hash,after_hash,key,reward,reward_source FROM evidence WHERE session=? ORDER BY step LIMIT ?",
                        (result.session,MAX_STEPS+1)).fetchall()
    if len(rows)!=result.steps or len(actions)!=2*len(rows) or rows[0][1]!=result.initial_frame:
        raise ValueError("Reasoning recording/evidence length differs")
    samples=[]
    for i,(step,before,after,key,reward,source) in enumerate(rows):
        request,outcome=actions[2*i:2*i+2]
        if (step!=i or request.get("event")!="action_request" or outcome.get("event")!="action_result" or
                request.get("step")!=i or outcome.get("step")!=i or request.get("key")!=key or key!=sequence[i] or
                source!="native" or outcome.get("reward_source")!="native" or type(reward) not in (int,float) or
                reward not in (-1,0,1) or outcome.get("reward")!=reward or
                outcome.get("terminal") is not (i==len(rows)-1) or i and before!=rows[i-1][2]):
            raise ValueError("Reasoning sample differs from native evidence")
        _action(key,CAPS)
        a=features(_frame(path,request.get("before"),before))
        b=features(_frame(path,outcome.get("after"),after))
        samples.append(Sample(seed,sequence[:i+1],i,a,b,before,after,key,reward,outcome["terminal"]))
    if sum(s.reward for s in samples)!=result.reward or events[-1].get("reward")!=result.reward:
        raise ValueError("Reasoning reward totals differ")
    return samples


def collect_split(split):
    if split not in SPLIT_SEEDS:
        raise ValueError("Invalid reasoning data split")
    samples={}
    with TemporaryDirectory(prefix="cv-play-reasoning-") as root:
        profile=Profile(Path(root))
        profile.bind_environment(GAME)
        for seed in SPLIT_SEEDS[split]:
            for sequence in product(CAPS.keys,repeat=MAX_STEPS):
                env=ReasoningRelay()
                try:
                    env.reset(seed)
                except BaseException:
                    env.close()
                    raise
                result=run_episode(env,profile,SequencePolicy(sequence),GOAL,learn=True,mode="reasoning-"+split,
                                   max_steps=MAX_STEPS,refresh_unchanged=True,expected_capabilities=CAPS)
                for sample in _samples(profile,result,seed,sequence,split):
                    identity=(sample.seed,sample.sequence)
                    if identity in samples and samples[identity]!=sample:
                        raise ValueError("Repeated reasoning prefix differs on paired reset")
                    samples[identity]=sample
                if len(samples)>MAX_TRANSITIONS:
                    raise ValueError("Reasoning transition budget exceeded")
    samples=tuple(samples.values())
    if len(canonical([s.describe() for s in samples]).encode())>MAX_FEATURE_BYTES:
        raise ValueError("Reasoning feature budget exceeded")
    return tuple(samples)
