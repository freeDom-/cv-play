"""Factorial frontier exploration and native multi-step credit experiment.

Only observed nonterminal visual transitions can suggest a frontier route.
No simulator state, synthetic rewards, or changed action authorization.
"""
from collections import Counter,deque
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from .actions import capabilities_for
from .active_collection import CollectionLedger,_state
from .algorithms import create_algorithm
from .continual_dqn import _read_session
from .dqn import DQNTrainer,BATCH
from .long_horizon import _sequence,episode_windows,update_windows
from .longitudinal import _complete
from .neural_training import GAMES,state_digest
from .qualification_v2 import _run
from .reasoning_artifacts import ReasoningArtifacts
from .replay import MAX_TRANSITIONS,MAX_BYTES
from .semantic_memory import ReadOnlySource,digest
from .storage import Profile,canonical
from .visual_robustness import scope as base_scope,_evaluate

KIND="strategic-learning-v1"
LEARNED=("uniform-one","frontier-one","uniform-long","frontier-long")
ARMS=LEARNED+("initial","random")
HORIZON=5
DEPTH=3
MAX_NODES=64
MIN_SUPPORT=2


class FrontierLedger(CollectionLedger):
    def __init__(self,caps):
        super().__init__(caps,guided=True)
        self.edges={}
        self.episode_support=Counter()

    def commit(self,collector,rows,*,step_budget):
        _sequence(rows)
        outcomes=[(_state(row.before),row.action,_state(row.after),row.terminal) for row in rows]
        result=super().commit(collector,rows,step_budget=step_budget)
        for state,key,after,terminal in outcomes:
            self.edges.setdefault((state,key),Counter())[(after,terminal)]+=1
        self.episode_support.update(set(outcomes))
        return result

    def successor(self,state,key):
        counts=self.edges.get((state,key))
        if not counts:
            return None
        total=sum(counts.values())
        (after,terminal),count=min(counts.items(),key=lambda x:(-x[1],x[0]))
        if (terminal or count<MIN_SUPPORT or 4*count<3*total or after==state
                or self.episode_support[state,key,after,terminal]<MIN_SUPPORT):
            return None
        return after

    def distance(self,state,local,blocked):
        queue=deque([(state,0)])
        visited={blocked,state}
        while queue:
            node,depth=queue.popleft()
            if any(self.counts[node,k]+local[node,k]==0 for k in self.caps.keys):
                return depth
            if depth>=DEPTH-1:
                continue
            for key in self.caps.keys:
                after=self.successor(node,key)
                if after is not None and after not in visited and len(visited)<MAX_NODES:
                    visited.add(after)
                    queue.append((after,depth+1))
        return DEPTH+1

    def exploration_choices(self,state,local,local_global):
        def rank(key):
            visits=self.counts[state,key]+local[state,key]
            if visits==0:
                distance=0
            else:
                after=self.successor(state,key)
                distance=DEPTH+2 if after is None else 1+self.distance(after,local,state)
            return (distance,local[state,key],visits,local_global[key]+self.global_counts[key])
        best=min(map(rank,self.caps.keys))
        return tuple(k for k in self.caps.keys if rank(k)==best)

    def diagnostics(self):
        result=super().diagnostics()
        edges=[[s,k,[[a,t,n,self.episode_support[s,k,a,t]] for (a,t),n in sorted(c.items())]]
               for (s,k),c in sorted(self.edges.items())]
        return dict(result,observed_edges=len(edges),supported_edges=sum(
            self.successor(s,k) is not None for s,k in self.edges),
            graph_sha256=digest(edges),frontier_depth=DEPTH,max_search_nodes=MAX_NODES,
            minimum_support=MIN_SUPPORT,minimum_contributing_episodes=MIN_SUPPORT)


def scope(game,episodes,steps,updates,seed):
    spec=base_scope(game,episodes,steps,updates,seed)
    spec.update(training_seeds=list(range(170000,170000+episodes)),
                seeds={s:list(range(b,b+4)) for s,b in (("development",100170000),("holdout",200170000))},
                arms=list(ARMS),training_views=["identity"],holdout_variants=["identity"],
                collection="paired-active-factorial",updates_per_episode=updates,
                native_horizons=[1,HORIZON],frontier_depth=DEPTH,max_nodes=MAX_NODES)
    return spec


class Arm:
    def __init__(self,caps,seed,name):
        self.policy=create_algorithm("neural-v1",keys=caps.keys,seed=seed,device="cpu")
        self.trainer=DQNTrainer(self.policy)
        self.ledger=FrontierLedger(caps) if name.startswith("frontier") else CollectionLedger(caps,guided=False)
        self.horizon=HORIZON if name.endswith("long") else 1
        self.windows=[]
        self.bytes=0
        self.sample_rng=random.Random(seed)
        self.action_rng=random.Random(seed+1)
        self.native_window_steps=0

    def collect(self,profile,spec,seed,epsilon):
        factory,goal=GAMES[spec["game"]]
        actor=self.ledger.episode(self.policy,self.action_rng.randrange(10**9),epsilon)
        row,batch,_=_run(factory,goal,profile,seed,spec["steps"],model=actor,learn=True,transitions=True)
        if not _complete(row,spec["steps"]) or len(batch)!=row["steps"]:
            raise ValueError("Incomplete strategic native trajectory")
        actual,_,verified=_read_session(ReadOnlySource(profile.root),batch[0].session)
        if actual["environment"]!=spec["game"] or verified!=batch:
            raise ValueError("Strategic replay differs")
        extra=sum(len(t.before)+len(t.after) for t in batch)
        if self.bytes+extra>MAX_BYTES or len(self.windows)+len(batch)>MAX_TRANSITIONS:
            raise ValueError("Strategic replay budget exceeded")
        windows=episode_windows(batch,horizon=self.horizon)
        metrics=self.ledger.commit(actor,batch,step_budget=spec["steps"])
        self.windows.extend(windows)
        self.bytes+=extra
        for _ in range(spec["updates_per_episode"]):
            batch=[(self.windows[int(self.sample_rng.random()*len(self.windows))],1.) for _ in range(BATCH)]
            self.native_window_steps+=sum(len(w.transitions) for w,_ in batch)
            update_windows(self.trainer,batch)
        return dict(row,epsilon=epsilon,collection=metrics,trajectory_sha256=digest([
            {k:v for k,v in w.first.describe().items() if k!="session"} for w in windows]))

    def metrics(self):
        return dict(optimizer_steps=self.trainer.updates,sampled_windows=self.trainer.updates*BATCH,
                    native_window_steps=self.native_window_steps,replay_transitions=len(self.windows),
                    replay_bytes=self.bytes,policy_sha256=state_digest(self.policy),
                    action_rng_sha256=digest(self.action_rng.getstate()),
                    sample_rng_sha256=digest(self.sample_rng.getstate()),
                    collection=self.ledger.diagnostics())


def _build(spec,root):
    caps=capabilities_for(GAMES[spec["game"]][0])
    arms={a:Arm(caps,spec["seed"],a) for a in LEARNED}
    initial=create_algorithm("neural-v1",keys=caps.keys,seed=spec["seed"],device="cpu")
    if any(state_digest(a.policy)!=state_digest(initial) for a in arms.values()):
        raise ValueError("Strategic initial weights differ")
    profiles={a:Profile(root/a) for a in LEARNED}
    for p in profiles.values():
        p.bind_environment(spec["game"])
    rows={a:[] for a in LEARNED}
    for i,seed in enumerate(spec["training_seeds"]):
        epsilon=max(.1,1-i/max(1,spec["episodes"]*.8))
        for a in LEARNED:
            rows[a].append(arms[a].collect(profiles[a],spec,seed,epsilon))
        if len({rows[a][-1]["initial_frame"] for a in LEARNED})!=1:
            raise ValueError("Strategic paired training initial observations differ")
    metrics={a:arm.metrics() for a,arm in arms.items()}
    expected=spec["episodes"]*spec["updates_per_episode"]
    if (any(m["optimizer_steps"]!=expected or m["sampled_windows"]!=expected*BATCH
                 or m["native_window_steps"]<expected*BATCH for m in metrics.values())
            or len({m["sample_rng_sha256"] for m in metrics.values()})!=1
            or len({m["action_rng_sha256"] for m in metrics.values()})!=1):
        raise ValueError("Strategic optimizer or RNG budgets differ")
    policies={a:arm.policy for a,arm in arms.items()}
    policies["initial"]=initial
    for p in policies.values():
        p.network.requires_grad_(False).eval()
    return dict(scope=spec,training=rows,metrics=metrics,
                development=_evaluate(spec,policies,"development","identity",root/"development",arms=ARMS),
                holdout_evaluated=False,promotion=False),policies


def train(root,*,game="gates",episodes=8,steps=24,updates=2,seed=7):
    spec=scope(game,episodes,steps,updates,seed)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="cv-play-strategic-train-") as directory:
        payload,_=_build(spec,Path(directory))
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def evaluate(root,ident,*,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit strategic holdout authorization required")
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    fields=("game","episodes","steps","updates","seed")
    if type(old) is not dict or not set(fields)<=old.keys():
        raise ValueError("Invalid strategic scope")
    spec=scope(*(old[k] for k in fields))
    if spec!=old:
        raise ValueError("Strategic scope or runtime differs")
    with TemporaryDirectory(prefix="cv-play-strategic-eval-") as directory:
        scratch=Path(directory)
        actual,policies=_build(spec,scratch/"reconstruct")
        if canonical(actual)!=canonical(stored):
            raise ValueError("Strategic training/development evidence differs")
        holdout=_evaluate(spec,policies,"holdout","identity",scratch/"holdout",arms=ARMS)
    frames={r["initial_frame"] for r in holdout["results"]["random"]}
    training={r["initial_frame"] for rows in actual["training"].values() for r in rows}
    development={r["initial_frame"] for r in actual["development"]["results"]["random"]}
    return dict(artifact=ident,scope=spec,metrics=actual["metrics"],development=actual["development"],
                holdout=holdout,train_overlap=len(frames&training),development_overlap=len(frames&development),
                holdout_evaluated=True,promotion=False,qualification_claim=False)


def summary(report):
    return dict(game=report["scope"]["game"],episodes=report["scope"]["episodes"],
                steps=report["scope"]["steps"],seed=report["scope"]["seed"],metrics=report["metrics"],
                development=report["development"]["summary"],holdout=report["holdout"]["summary"],
                train_overlap=report["train_overlap"],development_overlap=report["development_overlap"],
                holdout_evaluated=True,promotion=False)
