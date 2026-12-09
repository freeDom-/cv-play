"""Predeclared longer-budget active-collection experiment.

Both learned arms retain native replay and optimizer state, differ only in
exploratory action choice, and consume identical fixed-size minibatches and
optimizer-step budgets. Holdout is separate and evaluates every frozen arm
and stage, not a holdout-selected winner.
"""
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from .actions import capabilities_for
from .active_collection import CollectionLedger
from .algorithms import create_algorithm
from .benchmarks import RandomBaseline
from .continual_dqn import _read_session,_runtime as replay_runtime
from .dqn import DQNTrainer,BATCH
from .dqn_resume import checkpoint,restore,_runtime
from .longitudinal import _complete,_summary
from .neural import validate_seed
from .neural_training import GAMES,state_digest
from .qualification_v2 import _run
from .reasoning_artifacts import ReasoningArtifacts
from .replay import MAX_TRANSITIONS,MAX_BYTES
from .semantic_memory import ReadOnlySource,digest
from .storage import Profile,canonical

KIND="active-learning-curves-v1"
GAMES_ALLOWED=("stages","gates","platformer","workshop","neural-chain")
LEARNED=("guided","uniform")
ARMS=LEARNED+("initial","random")
TRAIN_BASE=80000
SEEDS={"development":tuple(range(100080000,100080004)),
       "holdout":tuple(range(200080000,200080004))}
MAX_STAGES=4
MAX_STAGE_EPISODES=16
MAX_UPDATES=16


def scope(games,horizons,episodes,updates,seed):
    validate_seed(seed)
    if (type(games) not in (tuple,list) or not games or
            any(type(g) is not str or g not in GAMES_ALLOWED for g in games)
            or len(set(games))!=len(games)
            or type(horizons) not in (tuple,list) or not 2<=len(horizons)<=MAX_STAGES
            or any(type(h) is not int or not 1<=h<=64 for h in horizons)
            or any(a>b for a,b in zip(horizons,horizons[1:]))
            or type(episodes) is not int or not 2<=episodes<=MAX_STAGE_EPISODES
            or type(updates) is not int or not 1<=updates<=MAX_UPDATES
            or sum(horizons)*episodes>MAX_TRANSITIONS):
        raise ValueError("Invalid bounded active learning budget")
    return dict(schema_version=1,games=list(games),seed=seed,
                stages=[dict(horizon=h,episodes=episodes,updates_per_episode=updates,
                             seeds=list(range(TRAIN_BASE+i*MAX_STAGE_EPISODES,
                                              TRAIN_BASE+i*MAX_STAGE_EPISODES+episodes)))
                        for i,h in enumerate(horizons)],
                evaluation_steps=horizons[-1],seeds={k:list(v) for k,v in SEEDS.items()},
                runtime=dict(replay=replay_runtime(),optimizer=_runtime()),capabilities={g:capabilities_for(GAMES[g][0]).describe() for g in games},
                arms=list(ARMS),batch_size=BATCH,sampling="uniform-with-replacement",
                selection="none",holdout_used_for_selection=False)


class ActiveCancelled(InterruptedError):
    """Explicit cooperative cancellation, not an arbitrary I/O interruption."""


def cancellation_point(cancelled):
    if cancelled is not None and cancelled():
        raise ActiveCancelled("Active learning cancelled at a safe boundary")


class Arm:
    def __init__(self,caps,seed,guided):
        self.policy=create_algorithm("neural-v1",keys=caps.keys,seed=seed,device="cpu")
        self.trainer=DQNTrainer(self.policy)
        self.ledger=CollectionLedger(caps,guided=guided)
        self.replay=[]
        self.bytes=0
        self.rng=random.Random(seed)
        self.action_rng=random.Random(seed+1)

    def collect(self,profile,game,seed,horizon,epsilon,updates,*,cancelled=None):
        cancellation_point(cancelled)
        factory,goal=GAMES[game]
        actor=self.ledger.episode(self.policy,self.action_rng.randrange(10**9),epsilon)
        row,batch,_=_run(factory,goal,profile,seed,horizon,model=actor,learn=True,transitions=True)
        if not _complete(row,horizon) or len(batch)!=row["steps"]:
            raise ValueError("Incomplete native active learning recording")
        actual,_,verified=_read_session(ReadOnlySource(profile.root),batch[0].session)
        if actual["environment"]!=game or verified!=batch:
            raise ValueError("Active learning recording differs from verified replay")
        extra=sum(len(t.before)+len(t.after) for t in batch)
        if len(self.replay)+len(batch)>MAX_TRANSITIONS or self.bytes+extra>MAX_BYTES:
            raise ValueError("Active learning replay budget exceeded")
        metrics=self.ledger.commit(actor,batch,step_budget=horizon)
        self.replay.extend(batch)
        self.bytes+=extra
        for _ in range(updates):
            cancellation_point(cancelled)
            # One independent random draw per sampled transition, even for
            # different replay lengths. Same exact minibatch size per step.
            self.trainer.update([self.replay[int(self.rng.random()*len(self.replay))]
                                 for _ in range(BATCH)])
        return dict(row,epsilon=epsilon,collection=metrics,trajectory_sha256=digest([
            {k:v for k,v in t.describe().items() if k!="session"} for t in batch]))

    def freeze(self):
        frozen=create_algorithm("neural-v1",keys=self.policy.keys,seed=self.policy.seed,device="cpu")
        frozen.restore_state(self.policy.export_state())
        frozen.network.requires_grad_(False).eval()
        ident,data=checkpoint(self.trainer,self.rng)
        restored,restored_rng=restore(ident,data,expected_keys=self.policy.keys)
        if (state_digest(restored.policy)!=state_digest(frozen) or restored_rng.getstate()!=self.rng.getstate()):
            raise ValueError("Frozen active optimizer checkpoint differs")
        return frozen,dict(policy_sha256=state_digest(frozen),optimizer_sha256=ident,
                           action_rng_sha256=digest(self.action_rng.getstate()),
                           optimizer_steps=self.trainer.updates,
                           sampled_transitions=self.trainer.updates*BATCH,
                           replay_transitions=len(self.replay),replay_bytes=self.bytes,
                           collection=self.ledger.diagnostics())


def _evaluate(game,policies,spec,split,root,*,factory_goal=None,trace_actions=False,cancelled=None):
    if split not in SEEDS:
        raise ValueError("Invalid active evaluation split")
    factory,goal=GAMES[game] if factory_goal is None else factory_goal
    caps=capabilities_for(factory)
    if set(policies)!=set(ARMS)-{"random"} or any(caps.extended or caps.keys!=p.keys for p in policies.values()):
        raise ValueError("Active evaluation action scope differs")
    before={a:state_digest(p) for a,p in policies.items()}
    rows={a:[] for a in ARMS}
    for i,seed in enumerate(spec["seeds"][split]):
        for arm in ARMS[i%len(ARMS):]+ARMS[:i%len(ARMS)]:
            cancellation_point(cancelled)
            row,_,audit=_run(factory,goal,Profile(root/f"{i}-{arm}"),seed,spec["evaluation_steps"],
                         model=RandomBaseline(seed) if arm=="random" else policies[arm])
            if not _complete(row,spec["evaluation_steps"]):
                raise ValueError("Incomplete active learning evaluation")
            if trace_actions:
                row["native_action_trace_sha256"]=digest([list(item[1:]) for item in audit])
            rows[arm].append(row)
        if len({r[-1]["initial_frame"] for r in rows.values()})!=1:
            raise ValueError("Active evaluation initial observations differ")
    if before!={a:state_digest(p) for a,p in policies.items()}:
        raise ValueError("Frozen active policy changed during evaluation")
    return dict(results=rows,summary={a:_summary(r) for a,r in rows.items()})


def _build_game(game,spec,root,*,cancelled=None,progress=None):
    cancellation_point(cancelled)
    caps=capabilities_for(GAMES[game][0])
    arms={a:Arm(caps,spec["seed"],a=="guided") for a in LEARNED}
    initial=create_algorithm("neural-v1",keys=caps.keys,seed=spec["seed"],device="cpu")
    initial.network.requires_grad_(False).eval()
    if any(state_digest(a.policy)!=state_digest(initial) for a in arms.values()):
        raise ValueError("Active learning initial weights differ")
    profiles={a:Profile(root/a) for a in LEARNED}
    for p in profiles.values():
        p.bind_environment(game)
    reports,policies=[],[]
    prior_controls=None
    episode=0
    count=sum(s["episodes"] for s in spec["stages"])
    for i,stage in enumerate(spec["stages"]):
        training={a:[] for a in LEARNED}
        for seed in stage["seeds"]:
            cancellation_point(cancelled)
            if progress is not None:
                progress(game=game,stage=i+1,episode=episode+1,total_episodes=count)
            epsilon=max(.1,1-episode/max(1,count*.8))
            for a in LEARNED:
                training[a].append(arms[a].collect(profiles[a],game,seed,stage["horizon"],epsilon,
                                                   stage["updates_per_episode"],cancelled=cancelled))
            if training["guided"][-1]["initial_frame"]!=training["uniform"][-1]["initial_frame"]:
                raise ValueError("Active paired training initial observations differ")
            episode+=1
        frozen,metrics={"initial":initial},{}
        for a in LEARNED:
            frozen[a],metrics[a]=arms[a].freeze()
        expected=sum(s["episodes"]*s["updates_per_episode"] for s in spec["stages"][:i+1])
        if (any(m["optimizer_steps"]!=expected or m["sampled_transitions"]!=expected*BATCH for m in metrics.values())
                or metrics["guided"]["action_rng_sha256"]!=metrics["uniform"]["action_rng_sha256"]):
            raise ValueError("Active optimizer budgets differ")
        cancellation_point(cancelled)
        development=_evaluate(game,frozen,spec,"development",root/f"dev-{i}",cancelled=cancelled)
        controls={a:development["results"][a] for a in ("initial","random")}
        if prior_controls is not None and controls!=prior_controls:
            raise ValueError("Active development controls differ")
        prior_controls=controls
        reports.append(dict(stage=i+1,training=training,metrics=metrics,development=development))
        policies.append(frozen)
    frames={r["initial_frame"] for report in reports for rows in report["training"].values() for r in rows}
    for report in reports:
        report["train_development_overlap"]=len(frames&{r["initial_frame"] for r in report["development"]["results"]["random"]})
    return dict(initial_sha256=state_digest(initial),stages=reports),policies,frames


def _build(spec,root):
    records,policies,frames={},{},{}
    for game in spec["games"]:
        records[game],policies[game],frames[game]=_build_game(game,spec,root/game)
    return dict(scope=spec,games=records,holdout_evaluated=False,promotion=False),policies,frames


def train(root,*,games=("stages","platformer"),horizons=(16,32,64),episodes=8,updates=8,seed=7):
    spec=scope(games,horizons,episodes,updates,seed)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="cv-play-active-train-") as directory:
        payload,_,_=_build(spec,Path(directory))
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def rebuild(root,ident,scratch):
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    if (type(old) is not dict or set(stored)!={"scope","games","holdout_evaluated","promotion"}
            or stored["holdout_evaluated"] is not False or stored["promotion"] is not False
            or not {"games","seed","stages"}<=old.keys() or type(old["stages"]) is not list
            or not 2<=len(old["stages"])<=MAX_STAGES
            or any(type(s) is not dict or set(s)!={"horizon","episodes","updates_per_episode","seeds"} for s in old["stages"])):
        raise ValueError("Invalid frozen active learning artifact")
    stages=old["stages"]
    spec=scope(old["games"],[s["horizon"] for s in stages],
               stages[0]["episodes"],stages[0]["updates_per_episode"],old["seed"])
    if old!=spec:
        raise ValueError("Active learning scope or runtime differs")
    actual,policies,frames=_build(spec,scratch)
    if canonical(actual)!=canonical(stored):
        raise ValueError("Active learning training/development evidence differs")
    return actual,policies,frames


def evaluate(root,ident):
    result={}
    with TemporaryDirectory(prefix="cv-play-active-eval-") as directory:
        scratch=Path(directory)
        stored,policies,frames=rebuild(root,ident,scratch/"reconstruct")
        spec=stored["scope"]
        for game in spec["games"]:
            reports=[]
            prior=None
            dev_frames={r["initial_frame"] for stage in stored["games"][game]["stages"]
                        for r in stage["development"]["results"]["random"]}
            for i,frozen in enumerate(policies[game]):
                report=_evaluate(game,frozen,spec,"holdout",scratch/f"holdout-{game}-{i}")
                controls={a:report["results"][a] for a in ("initial","random")}
                if prior is not None and prior!=controls:
                    raise ValueError("Active holdout controls differ")
                prior=controls
                test_frames={r["initial_frame"] for r in report["results"]["random"]}
                reports.append(dict(stage=i+1,holdout=report,
                                    train_holdout_overlap=len(frames[game]&test_frames),
                                    development_holdout_overlap=len(dev_frames&test_frames)))
            result[game]=reports
    return dict(artifact=ident,scope=spec,training=stored["games"],games=result,
                holdout_evaluated=True,promotion=False,qualification_claim=False,
                cross_game_reward_aggregation=False)


def summary(report):
    games={}
    for game,rows in report["games"].items():
        stages=report["training"][game]["stages"]
        games[game]=[dict(stage=r["stage"],metrics=t["metrics"],
                          development=t["development"]["summary"],holdout=r["holdout"]["summary"],
                          train_development_overlap=t["train_development_overlap"],
                          train_holdout_overlap=r["train_holdout_overlap"],
                          development_holdout_overlap=r["development_holdout_overlap"])
                     for t,r in zip(stages,rows)]
    return dict(games=games,stages=report["scope"]["stages"],evaluation_steps=report["scope"]["evaluation_steps"],
                holdout_evaluated=report["holdout_evaluated"],promotion=False,qualification_claim=False)
