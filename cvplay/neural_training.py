"""Bounded neural checkpoints and explicit replay-based supervised warm start."""
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import re
import sqlite3

import torch
from PIL import __version__ as pillow_version

from .actions import capabilities_for
from .core import Decision
from .algorithms import create_algorithm
from .benchmark_games import SPLIT_SEEDS, TimingPlatformer, ResourceWorkshop
from .benchmarks import RandomBaseline
from .demo import DemoGame
from .engine import run_episode
from .neural import ENCODER, NeuralPolicy, validate_seed, resolve_device
from .puzzle import GatePuzzle
from .neural_benchmark import NeuralChain
from .actor_benchmark import ActorChallenge
from .selfplay_game import TakeawayDuel,GAME as SELFPLAY_GAME
from .actor_critic import ActorCriticPolicy, action_catalog
from .actions import action_dict
import random
from .replay import ReplayStore
from .storage import Profile, canonical

GAMES = {
    "stages": (DemoGame,"Complete three stages"),
    "gates": (GatePuzzle,"Open four gates"),
    "platformer": (TimingPlatformer,"Reach the flag"),
    "workshop": (ResourceWorkshop,"Complete the visible objective"),
    "neural-chain": (NeuralChain,"Complete the visible objective"),
    "actor-challenge": (ActorChallenge,"Complete the visible objective"),
}
MAX_PAYLOAD = 2 * 1024 * 1024
MAX_CHECKPOINTS = 16
MAX_TOTAL = 16 * 1024 * 1024
DIGEST = re.compile(r"[a-f0-9]{64}")


def state_digest(policy):
    return sha256(canonical(policy.export_state()).encode()).hexdigest()


class ReadOnlyNeuralProfile:
    def __init__(self,root):
        self.root = Path(root)

    def connect(self):
        path = self.root/"knowledge.sqlite3"
        if not path.is_file() or path.is_symlink() or self.root.is_symlink():
            raise ValueError("A matching existing neural profile is required")
        db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=10)
        db.execute("PRAGMA query_only=ON")
        return db



def game_scope(profile, game):
    if game not in GAMES and game!=SELFPLAY_GAME:
        raise ValueError("Neural policies require a registered offline environment")
    with closing(profile.connect()) as db:
        row = db.execute("SELECT value FROM metadata WHERE key='environment'").fetchone()
    if row != (game,):
        raise ValueError("Neural policy requires a matching bound profile")
    caps = capabilities_for(TakeawayDuel if game==SELFPLAY_GAME else GAMES[game][0])
    if game in ("actor-challenge",SELFPLAY_GAME):
        return dict(schema_version=1,algorithm="actor-critic-v1",encoder=ENCODER,
                    environment=game,capabilities=caps.describe(),
                    catalog=[action_dict(a) for a in action_catalog(caps)]),caps
    if caps.extended or not caps.keys:
        raise ValueError("Neural v1 requires discrete key-only capabilities")
    return dict(schema_version=1,algorithm="neural-v1",encoder=ENCODER,
                environment=game,capabilities=caps.describe()),caps


def new_policy(scope,caps,seed,device):
    if scope["algorithm"]=="actor-critic-v1":
        return create_algorithm("actor-critic-v1",capabilities=caps,seed=seed,device=device)
    return create_algorithm("neural-v1",keys=caps.keys,seed=seed,device=device)


class CatalogRandom:
    def __init__(self,policy,seed):
        self.policy=policy
        self.rng=random.Random(seed)

    def decide_action(self,obs,caps,history,goal):
        if caps!=self.policy.capabilities:
            raise ValueError("Random baseline scope differs")
        return Decision(self.rng.choice(self.policy.actions))


class NeuralCheckpoints:
    def __init__(self, profile, game):
        self.profile = profile
        self.scope,self.caps = game_scope(profile,game)

    def connect(self, *, write=False):
        path = self.profile.root/"neural.sqlite3"
        if write:
            if path.is_symlink():
                raise ValueError("Invalid neural checkpoint path")
            return sqlite3.connect(path,timeout=10)
        if not path.is_file() or path.is_symlink():
            raise ValueError("No neural checkpoints")
        return sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=10)

    def save(self, policy, training):
        if self.scope["algorithm"]=="actor-critic-v1":
            if not isinstance(policy,ActorCriticPolicy) or policy.capabilities!=self.caps or policy.catalog()!=self.scope["catalog"]:
                raise ValueError("Invalid actor checkpoint scope")
        elif not isinstance(policy,NeuralPolicy) or policy.keys!=self.caps.keys:
            raise ValueError("Invalid neural policy scope")
        if not isinstance(training,dict):
            raise ValueError("Invalid training metadata")
        payload = canonical(dict(scope=self.scope,seed=policy.seed,torch_version=str(torch.__version__),
                                 training=training,state=policy.export_state()))
        raw = payload.encode()
        if len(raw)>MAX_PAYLOAD:
            raise ValueError("Neural checkpoint exceeds budget")
        ident = sha256(raw).hexdigest()
        with closing(self.connect(write=True)) as db,db:
            db.execute("CREATE TABLE IF NOT EXISTS checkpoints (id TEXT PRIMARY KEY,payload TEXT NOT NULL)")
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT CASE WHEN length(CAST(payload AS BLOB))<=? THEN payload END FROM checkpoints WHERE id=?", (MAX_PAYLOAD,ident)).fetchone()
            if row:
                if row[0]!=payload:
                    raise ValueError("Neural checkpoint identity collision or corruption")
                return ident
            count,used = db.execute("SELECT COUNT(*),COALESCE(SUM(length(CAST(payload AS BLOB))),0) FROM checkpoints").fetchone()
            if count>=MAX_CHECKPOINTS or used+len(raw)>MAX_TOTAL:
                raise ValueError("Neural checkpoint budget exhausted")
            db.execute("INSERT INTO checkpoints VALUES (?,?)",(ident,payload))
        return ident

    def load(self, ident, *, device="cpu"):
        if not isinstance(ident,str) or not DIGEST.fullmatch(ident):
            raise ValueError("Invalid neural checkpoint identity")
        with closing(self.connect()) as db:
            row = db.execute("SELECT CASE WHEN length(CAST(payload AS BLOB))<=? THEN payload END FROM checkpoints WHERE id=?", (MAX_PAYLOAD,ident)).fetchone()
        if not row or not isinstance(row[0],str):
            raise ValueError("Unknown or oversized neural checkpoint")
        payload = row[0]
        if sha256(payload.encode()).hexdigest()!=ident:
            raise ValueError("Neural checkpoint checksum mismatch")
        data = json.loads(payload)
        if (not isinstance(data,dict) or set(data)!={"scope","seed","torch_version","training","state"}
                or data["scope"]!=self.scope or canonical(data)!=payload or not isinstance(data["training"],dict)
                or not isinstance(data["torch_version"],str) or len(data["torch_version"])>128):
            raise ValueError("Neural checkpoint schema or scope mismatch")
        policy = new_policy(self.scope,self.caps,validate_seed(data["seed"]),device)
        policy.restore_state(data["state"])
        return policy,data["training"]


def fit_replay(profile,game,*,seed=0,epochs=30,batch=32,device="cpu"):
    scope,caps = game_scope(profile,game)
    if scope["algorithm"]!="neural-v1":
        raise ValueError("Warm start supports key-only policies")
    validate_seed(seed)
    resolve_device(device)
    if type(epochs) is not int or not 1<=epochs<=100 or type(batch) is not int or not 1<=batch<=32:
        raise ValueError("Invalid neural fitting budget")
    store = ReplayStore(profile)
    if store.status()["scope"] != dict(schema_version=1,environment=game,capabilities=caps.describe()):
        raise ValueError("Matching imported replay data required")
    transitions = store.sample(batch,seed)
    examples = [(t.before,t.action) for t in transitions if t.reward_source=="native" and t.reward is not None and t.reward>0]
    if not examples:
        raise ValueError("Sample has no positive native reward transitions")
    policy = create_algorithm("neural-v1",keys=caps.keys,seed=seed,device=device)
    initial_sha256 = state_digest(policy)
    metrics = policy.fit_actions(examples,epochs=epochs)
    training = dict(method="positive-native-action-warmstart",seed=seed,batch=batch,device=device,
                    initial_state_sha256=initial_sha256,torch_version=str(torch.__version__),pillow_version=pillow_version,
                    sample=[t.describe() for t in transitions],metrics=metrics)
    ident = NeuralCheckpoints(profile,game).save(policy,training)
    return dict(checkpoint=ident,scope=scope,training=training,promotion=False)


def evaluate_neural(profile,game,ident,*,split="holdout",max_steps=12,device="cpu"):
    if game==SELFPLAY_GAME:
        raise ValueError("Use the role-balanced self-play evaluator")
    if split not in ("development","holdout") or type(max_steps) is not int or not 1<=max_steps<=64:
        raise ValueError("Invalid neural evaluation specification")
    scope,caps = game_scope(profile,game)
    candidate,training = NeuralCheckpoints(profile,game).load(ident,device=device)
    initial = new_policy(scope,caps,candidate.seed,device)
    initial_verified = (training.get("initial_state_sha256")==state_digest(initial) and
                        training.get("torch_version")==str(torch.__version__) and training.get("pillow_version")==pillow_version)
    factory,goal = GAMES[game]
    results = {name:[] for name in ("initial","candidate","random")}
    with TemporaryDirectory(prefix="cv-play-neural-eval-") as root:
        scratch = Profile(Path(root))
        for index,seed in enumerate(SPLIT_SEEDS[split]):
            names = tuple(results)
            shift = index%len(names)
            for name in names[shift:]+names[:shift]:
                env = factory()
                try:
                    env.reset(seed)
                except BaseException:
                    env.close()
                    raise
                random_policy = CatalogRandom(candidate,seed) if isinstance(candidate,ActorCriticPolicy) else RandomBaseline(seed)
                model = initial if name=="initial" else candidate if name=="candidate" else random_policy
                result = run_episode(env,scratch,model,goal,mode="evaluate",max_steps=max_steps,
                                     refresh_unchanged=True,expected_capabilities=caps)
                row = asdict(result)
                del row["session"]
                results[name].append(dict(row,seed=seed))
            if len({rows[-1]["initial_frame"] for rows in results.values()})!=1:
                raise RuntimeError("Neural evaluation pairing failed")
    summary = {}
    for name,rows in results.items():
        n = len(rows)
        known = all(row["reward"] is not None and not row["unknown_rewards"] for row in rows)
        summary[name] = dict(mean_reward=sum(row["reward"] for row in rows)/n if known else None,
                            terminal_rate=sum(row["terminal"] for row in rows)/n,
                            mean_steps=sum(row["steps"] for row in rows)/n,
                            http_requests=sum(row["http_requests"] for row in rows))
    return dict(schema_version=1,scope=scope,checkpoint=ident,split=split,seeds=list(SPLIT_SEEDS[split]),
                training=training,max_steps=max_steps,summary=summary,results=results,
                initial_baseline_verified=initial_verified, evaluation_device=device,
                split_isolation_verified=False,promotion=False,recordings_retained=False)
