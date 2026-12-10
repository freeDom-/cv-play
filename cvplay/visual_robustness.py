"""Matched DQN augmentation experiment with original, verified native replay.

Transform model inputs only, never recordings, rewards or action authority.
Photometric/geometric invariance is a hypothesis, not a game rule.
"""
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from .actions import capabilities_for
from .algorithms import create_algorithm
from .benchmarks import RandomBaseline
from .continual_dqn import _read_session, _runtime as replay_runtime
from .dqn import DQNTrainer, BATCH
from .dqn_resume import _runtime as optimizer_runtime
from .longitudinal import _complete, _summary
from .neural import encode_png, validate_seed
from .neural_training import GAMES, state_digest
from .qualification_v2 import _run
from .reasoning_artifacts import ReasoningArtifacts
from .replay import MAX_BYTES, MAX_TRANSITIONS
from .semantic_memory import ReadOnlySource, digest
from .storage import Profile, canonical
from .transfer_probe import VARIANTS, variant_factory

KIND = "visual-robustness-v1"
GAMES_ALLOWED = ("stages", "platformer", "gates", "workshop")
ARMS = ("augmented", "plain", "initial", "random")
TRAIN_VIEWS = ("identity", "dim", "bright", "shift", "shrink", "swap-rg")
SEEDS = {"development": tuple(range(100110000, 100110004)),
         "holdout": tuple(range(200110000, 200110004))}


def view(frame, name):
    """Fixed, bounded CPU model-input transform, preserving tensor geometry."""
    if name not in TRAIN_VIEWS or frame.shape != (3, 24, 24):
        raise ValueError("Invalid training visual view")
    if name == "identity":
        return frame
    if name == "dim":
        return frame * .8
    if name == "bright":
        return (frame * 1.15).clamp(0, 1)
    if name == "swap-rg":
        return frame[[1, 0, 2]]
    if name == "shift":
        return F.pad(frame[:, :, :-2], (2, 0, 0, 0), value=0.)
    small = F.interpolate(frame.unsqueeze(0), size=(21, 21), mode="bilinear",
                          align_corners=False).squeeze(0)
    return F.pad(small, (1, 2, 1, 2), value=0.)


class ViewTrainer(DQNTrainer):
    def __init__(self, policy, seed, *, augmented):
        super().__init__(policy)
        self.augmented = augmented
        self.view_rng = random.Random(seed)
        self.views = {v: 0 for v in TRAIN_VIEWS}

    def _encode_pair(self, transition):
        # Same RNG consumption for controls; same transform for both endpoints.
        choice = self.view_rng.choice(TRAIN_VIEWS)
        name = choice if self.augmented else "identity"
        self.views[name] += 1
        return (view(encode_png(transition.before), name),
                view(encode_png(transition.after), name))


def scope(game, episodes, steps, updates, seed):
    validate_seed(seed)
    if (type(game) is not str or game not in GAMES_ALLOWED
            or type(episodes) is not int or not 2 <= episodes <= 16
            or type(steps) is not int or not 1 <= steps <= 64
            or type(updates) is not int or not 1 <= updates <= 64
            or episodes * steps > MAX_TRANSITIONS):
        raise ValueError("Invalid bounded robustness experiment")
    caps = capabilities_for(GAMES[game][0])
    if caps.extended or not caps.keys:
        raise ValueError("Robustness requires key-only capabilities")
    return dict(schema_version=1, game=game, episodes=episodes, steps=steps,
                updates=updates, seed=seed, batch=BATCH, capabilities=caps.describe(),
                training_seeds=list(range(110000, 110000+episodes)),
                seeds={k:list(v) for k,v in SEEDS.items()},
                training_views=list(TRAIN_VIEWS), holdout_variants=list(VARIANTS),
                runtime=dict(replay=replay_runtime(), optimizer=optimizer_runtime()),
                collection="shared-seeded-random", selection="none")


def _evaluate(spec, policies, split, variant, root, *, arms=ARMS):
    factory, goal = GAMES[spec["game"]]
    if variant != "identity":
        factory = variant_factory(factory, variant)
    caps=capabilities_for(factory)
    if (caps.describe()!=spec["capabilities"] or set(policies)!=set(arms)-{"random"}
            or any(p.keys!=caps.keys for p in policies.values())):
        raise ValueError("Frozen robustness scope differs")
    before = {a:state_digest(p) for a,p in policies.items()}
    rows = {a:[] for a in arms}
    for i, seed in enumerate(spec["seeds"][split]):
        for arm in arms[i%len(arms):]+arms[:i%len(arms)]:
            row, _, audit = _run(factory, goal, Profile(root/f"{i}-{arm}"), seed,
                                 spec["steps"], model=RandomBaseline(seed) if arm=="random" else policies[arm])
            if not _complete(row, spec["steps"]):
                raise ValueError("Incomplete robustness evaluation")
            row["native_action_trace_sha256"] = digest([list(item[1:]) for item in audit])
            rows[arm].append(row)
        if len({r[-1]["initial_frame"] for r in rows.values()}) != 1:
            raise ValueError("Paired robustness observations differ")
    if before != {a:state_digest(p) for a,p in policies.items()}:
        raise ValueError("Frozen robustness policy changed")
    return dict(results=rows, summary={a:_summary(r) for a,r in rows.items()})


def _collect(spec, root):
    game=spec["game"]
    factory, goal=GAMES[game]
    source=Profile(root)
    source.bind_environment(game)
    dataset, records=[], []
    used=0
    for seed in spec["training_seeds"]:
        row,batch,_=_run(factory,goal,source,seed,spec["steps"],
                         model=RandomBaseline(seed),learn=True,transitions=True)
        if not _complete(row,spec["steps"]) or len(batch)!=row["steps"]:
            raise ValueError("Incomplete robustness training trajectory")
        actual,_,verified=_read_session(ReadOnlySource(source.root),batch[0].session)
        if actual["environment"]!=game or verified!=batch:
            raise ValueError("Robustness replay differs from native recording")
        used+=sum(len(t.before)+len(t.after) for t in batch)
        if used>MAX_BYTES or len(dataset)+len(batch)>MAX_TRANSITIONS:
            raise ValueError("Robustness replay exceeds bounds")
        dataset.extend(batch)
        records.append(dict(row,trajectory_sha256=digest([
            {k:v for k,v in t.describe().items() if k!="session"} for t in batch])))
    return dataset, records, used


def _build(spec, root):
    caps=capabilities_for(GAMES[spec["game"]][0])
    dataset,records,used=_collect(spec,root/"source")
    policies={a:create_algorithm("neural-v1",keys=caps.keys,seed=spec["seed"],device="cpu")
              for a in ARMS if a!="random"}
    initial=state_digest(policies["initial"])
    if any(state_digest(p)!=initial for p in policies.values()):
        raise ValueError("Initial weights differ")
    trainers={a:ViewTrainer(policies[a],spec["seed"]+1,augmented=a=="augmented")
              for a in ("augmented","plain")}
    rng=random.Random(spec["seed"])
    for _ in range(spec["updates"]):
        batch=[dataset[rng.randrange(len(dataset))] for _ in range(BATCH)]
        for trainer in trainers.values():
            trainer.update(batch)
    if trainers["plain"].view_rng.getstate()!=trainers["augmented"].view_rng.getstate():
        raise ValueError("Augmentation RNG budgets differ")
    for p in policies.values():
        p.network.requires_grad_(False).eval()
    metrics={a:dict(policy_sha256=state_digest(t.policy), optimizer_steps=t.updates,
                    sampled_transitions=t.updates*BATCH, views=t.views)
             for a,t in trainers.items()}
    expected=spec["updates"]
    if any(m["optimizer_steps"]!=expected or m["sampled_transitions"]!=expected*BATCH
           or sum(m["views"].values())!=expected*BATCH for m in metrics.values()):
        raise ValueError("Matched robustness budgets differ")
    development=_evaluate(spec,policies,"development","identity",root/"development")
    return dict(scope=spec,training=records,replay_transitions=len(dataset),replay_bytes=used,
                initial_sha256=initial,metrics=metrics,development=development,
                holdout_evaluated=False,promotion=False),policies


def train(root, *, game="stages", episodes=8, steps=16, updates=32, seed=7):
    spec=scope(game,episodes,steps,updates,seed)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="cv-play-robust-train-") as directory:
        payload,_=_build(spec,Path(directory))
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def evaluate(root, ident, *, authorize=False):
    if authorize is not True:
        raise ValueError("Explicit robustness holdout authorization required")
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    if not isinstance(old,dict) or not {"game","episodes","steps","updates","seed"}<=old.keys():
        raise ValueError("Invalid robustness scope")
    spec=scope(old["game"],old["episodes"],old["steps"],old["updates"],old["seed"])
    if spec!=old:
        raise ValueError("Robustness scope or runtime differs")
    with TemporaryDirectory(prefix="cv-play-robust-eval-") as directory:
        scratch=Path(directory)
        actual,policies=_build(spec,scratch/"reconstruct")
        if canonical(actual)!=canonical(stored):
            raise ValueError("Robustness training/development reconstruction differs")
        results={}
        train_frames={r["initial_frame"] for r in stored["training"]}
        dev_frames={r["initial_frame"] for r in stored["development"]["results"]["random"]}
        fields=("seed","reward","terminal","steps","unknown_rewards","http_requests","native_action_trace_sha256")
        baseline=None
        for variant in VARIANTS:
            report=_evaluate(spec,policies,"holdout",variant,scratch/variant)
            rows=report["results"]["random"]
            trace=[tuple(r[k] for k in fields) for r in rows]
            frames=[r["initial_frame"] for r in rows]
            if baseline is None:
                baseline=trace
                identity_frames=frames
            elif trace!=baseline:
                raise ValueError("Visual variation changed native random trace")
            results[variant]=dict(report,changed_initial_frames=sum(a!=b for a,b in zip(identity_frames,frames)),
                                  train_overlap=len(train_frames&set(frames)),
                                  development_overlap=len(dev_frames&set(frames)),
                                  greedy_agreement={a:sum(x["native_action_trace_sha256"]==y["native_action_trace_sha256"]
                                      for x,y in zip(results["identity"]["results"][a],report["results"][a]))
                                      if variant!="identity" else len(rows) for a in ARMS if a!="random"})
    return dict(artifact=ident,scope=spec,metrics=stored["metrics"],results=results,
                holdout_evaluated=True,promotion=False,qualification_claim=False)
