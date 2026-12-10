"""Matched target-native DQN adaptation of a reconstructed source encoder.

The target receives a new game-local head, never a source action head.
All learned arms consume the exact same target replay and minibatches.
"""
from hashlib import sha256
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from .dqn import BATCH
from .multisource_encoder import rebuild
from .neural import export_parameters, restore_parameters
from .neural_training import state_digest
from .reasoning_artifacts import ReasoningArtifacts
from .relative_learning import RelativePolicy, RelativeTrainer
from .semantic_memory import digest, _separate
from .storage import canonical
from .visual_robustness import scope as base_scope, _collect, _evaluate

KIND = "few-shot-adaptation-v1"
LEARNERS = ("scratch", "frozen-transfer", "finetuned-transfer", "frozen-random")
ARMS = LEARNERS + ("initial", "initial-transfer", "random")


def scope(source, ident, episodes, steps, updates, seed, repetition=0):
    if type(repetition) is not int or not 0<=repetition<=2:
        raise ValueError("Invalid adaptation repetition")
    offset=repetition*128
    prior = source["scope"]
    target = prior["reserved_target"]
    spec = base_scope(target, episodes, steps, updates, seed)
    spec.update(training_seeds=list(range(210000+offset, 210000+offset+episodes)),
                seeds={"development":list(range(100210000+offset,100210004+offset)),
                       "holdout":list(range(200210000+offset,200210004+offset))},
                repetition=repetition,
                training_views=["identity"], arms=list(ARMS),
                source_artifact=ident, source_games=prior["sources"],
                encoder_sha256=source["checkpoint"]["sha256"],
                input_representation=prior["input_representation"],
                checkpoints=sorted({1,max(1,updates//2),updates}),
                target_collection="shared-seeded-random", selection="none")
    return spec


def _encoder_digest(policy):
    return digest(export_parameters(policy.network.encoder))


def _build(spec, source, root):
    rows, records, size = _collect(spec, root/"target-train")
    keys = tuple(spec["capabilities"]["keys"])
    kind = spec["input_representation"]
    policies = {arm:RelativePolicy(keys,spec["seed"],kind)
                for arm in ARMS if arm!="random"}
    initial = state_digest(policies["initial"])
    initial_encoder = _encoder_digest(policies["initial"])
    head = digest(export_parameters(policies["initial"].network.head))
    if any(state_digest(p)!=initial for p in policies.values()):
        raise ValueError("Initial target policy weights differ")
    for arm in ("frozen-transfer","finetuned-transfer","initial-transfer"):
        restore_parameters(policies[arm].network.encoder,
                           source["checkpoint"]["parameters"],"cpu")
        if _encoder_digest(policies[arm])!=spec["encoder_sha256"]:
            raise ValueError("Transferred encoder digest differs")
    if any(digest(export_parameters(p.network.head))!=head for p in policies.values()):
        raise ValueError("Target heads differ")
    for arm in ("frozen-transfer","frozen-random"):
        policies[arm].network.encoder.requires_grad_(False)
    trainers = {arm:RelativeTrainer(policies[arm]) for arm in LEARNERS}
    initial_encoders = {arm:_encoder_digest(p) for arm,p in policies.items()}
    rng = random.Random(spec["seed"])
    transcript = sha256()
    stages, frozen = [], []
    controls=None
    for step in range(1,spec["updates"]+1):
        indices=[rng.randrange(len(rows)) for _ in range(BATCH)]
        transcript.update(canonical(indices).encode()+b"\n")
        batch=[rows[i] for i in indices]
        for trainer in trainers.values():
            trainer.update(batch)
        if step not in spec["checkpoints"]:
            continue
        snapshots={}
        for arm,p in policies.items():
            copy=RelativePolicy(keys,spec["seed"],kind)
            copy.restore_state(p.export_state())
            copy.network.requires_grad_(False).eval()
            snapshots[arm]=copy
        metrics={}
        for arm,t in trainers.items():
            enc=_encoder_digest(t.policy)
            if arm in ("frozen-transfer","frozen-random") and enc!=initial_encoders[arm]:
                raise ValueError("Frozen target encoder changed")
            if t.updates!=step:
                raise ValueError("Target optimizer budgets differ")
            metrics[arm]=dict(updates=t.updates,sampled=t.updates*BATCH,
                trainable_parameters=sum(p.numel() for p in t.policy.network.parameters()
                                         if p.requires_grad),
                encoder_sha256=enc, policy_sha256=state_digest(t.policy))
        development=_evaluate(spec,snapshots,"development","identity",
                              root/f"development-{step}",arms=ARMS)
        current={a:development["results"][a] for a in ("initial","initial-transfer","random")}
        if controls is not None and current!=controls:
            raise ValueError("Frozen development controls differ")
        controls=current
        stages.append(dict(updates=step,sampling_sha256=transcript.hexdigest(),
                           metrics=metrics,development=development))
        frozen.append(snapshots)
    cost=dict(source_optimizer_steps=source["checkpoint"]["optimizer_steps"],
              source_samples=source["checkpoint"]["samples"],
              source_training_transitions=sum(r["training_transitions"]
                                               for r in source["sources"].values()),
              source_development_transitions=sum(r["development_transitions"]
                                                  for r in source["sources"].values()))
    return dict(scope=spec,source_cost=cost,training=records,replay_bytes=size,
                replay_transitions=len(rows),initial_policy_sha256=initial,
                initial_head_sha256=head,initial_encoder_sha256=initial_encoder,
                initial_encoders=initial_encoders,stages=stages,
                holdout_evaluated=False,promotion=False),frozen


def train(root,source_root,source_artifact,*,episodes=4,steps=16,updates=16,seed=7,repetition=0):
    _separate(source_root,root)
    # Source evidence is reconstructed before any target collection.
    source,_=rebuild(source_root,source_artifact)
    spec=scope(source,source_artifact,episodes,steps,updates,seed,repetition)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="cv-play-adaptation-") as directory:
        payload,_=_build(spec,source,Path(directory))
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def evaluate(root,ident,source_root,*,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit adaptation holdout authorization required")
    _separate(source_root,root)
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    if type(old) is not dict or not {"source_artifact","episodes","steps","updates","seed","repetition"}<=old.keys():
        raise ValueError("Invalid adaptation artifact scope")
    source,_=rebuild(source_root,old["source_artifact"])
    spec=scope(source,old["source_artifact"],old["episodes"],old["steps"],
               old["updates"],old["seed"],old["repetition"])
    if canonical(spec)!=canonical(old):
        raise ValueError("Adaptation source or target scope differs")
    with TemporaryDirectory(prefix="cv-play-adaptation-eval-") as directory:
        scratch=Path(directory)
        actual,frozen=_build(spec,source,scratch/"reconstruct")
        if canonical(actual)!=canonical(stored):
            raise ValueError("Adaptation training/development evidence differs")
        stages=[]
        controls=None
        train_frames={r["initial_frame"] for r in stored["training"]}
        for stage,policies in zip(stored["stages"],frozen):
            holdout=_evaluate(spec,policies,"holdout","identity",
                              scratch/f"holdout-{stage['updates']}",arms=ARMS)
            current={a:holdout["results"][a] for a in ("initial","initial-transfer","random")}
            if controls is not None and current!=controls:
                raise ValueError("Frozen holdout controls differ")
            controls=current
            frames={r["initial_frame"] for r in holdout["results"]["random"]}
            dev_frames={r["initial_frame"] for r in stage["development"]["results"]["random"]}
            paired={a:[x["reward"]-y["reward"] for x,y in
                       zip(holdout["results"][a],holdout["results"]["scratch"])]
                    for a in LEARNERS if a!="scratch"}
            stages.append(dict(stage,holdout=holdout,paired_reward_delta=paired,
                               train_overlap=len(frames&train_frames),
                               development_overlap=len(frames&dev_frames)))
    return dict(artifact=ident,scope=spec,source_cost=stored["source_cost"],
                replay_transitions=stored["replay_transitions"],replay_bytes=stored["replay_bytes"],
                stages=stages,holdout_evaluated=True,promotion=False,
                qualification_claim=False)


def summary(report):
    return dict(scope=report["scope"],source_cost=report["source_cost"],
                replay_transitions=report["replay_transitions"],
                stages=[dict(updates=s["updates"],metrics=s["metrics"],
                             holdout=s["holdout"]["summary"],
                             paired_reward_delta=s["paired_reward_delta"],
                             train_overlap=s["train_overlap"],
                             development_overlap=s["development_overlap"])
                        for s in report["stages"]],
                holdout_evaluated=True,promotion=False)
