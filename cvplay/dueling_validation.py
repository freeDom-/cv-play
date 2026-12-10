"""Matched multi-seed plain/Double/dueling native replay comparison.

Only the predeclared arms are evaluated; no holdout selection or promotion.
Every repetition and game is reconstructed before any holdout access.
"""
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import math

from .actions import capabilities_for
from .advanced_dqn import AdvancedPolicy,Trainer
from .dqn import DQNTrainer,BATCH
from .long_horizon import episode_windows
from .neural_training import GAMES,state_digest
from .reasoning_artifacts import ReasoningArtifacts
from .semantic_memory import digest
from .storage import canonical
from .visual_robustness import scope as base_scope,_collect,_evaluate,GAMES_ALLOWED

KIND="dueling-validation-v1"
ARMS=("plain","double","dueling","initial","random")
LEARNED=ARMS[:3]
MAX_REPETITIONS=5


def scope(games,episodes,steps,updates,seeds):
    if (type(games) not in (tuple,list) or not 1<=len(games)<=2
            or any(type(g) is not str or g not in GAMES_ALLOWED for g in games)
            or len(set(games))!=len(games) or type(seeds) not in (tuple,list)
            or not 2<=len(seeds)<=MAX_REPETITIONS
            or any(type(s) is not int or not 0<=s<10**9 for s in seeds)
            or len(set(seeds))!=len(seeds)):
        raise ValueError("Invalid multi-seed dueling scope")
    specs={}
    for game in games:
        reps=[]
        for i,seed in enumerate(seeds):
            spec=base_scope(game,episodes,steps,updates,seed)
            spec.update(training_seeds=list(range(150000+i*128,150000+i*128+episodes)),
                        seeds={k:list(range(b+i*128,b+i*128+4)) for k,b in
                               (("development",100150000),("holdout",200150000))},
                        training_views=["identity"],holdout_variants=["identity"],arms=list(ARMS))
            reps.append(spec)
        specs[game]=reps
    return dict(schema_version=1,games=list(games),episodes=episodes,steps=steps,updates=updates,
                seeds=list(seeds),experiments=specs,arms=list(ARMS),selection="none")


def _build_one(spec,root):
    rows,records,size=_collect(spec,root/"source")
    episodes=[]
    for row in rows:
        if not episodes or row.session!=episodes[-1][0].session:
            episodes.append([])
        episodes[-1].append(row)
    windows=tuple(w for ep in episodes for w in episode_windows(ep,horizon=1))
    if len(windows)!=len(rows):
        raise ValueError("Matched replay length differs")
    caps=capabilities_for(GAMES[spec["game"]][0])
    policies={a:AdvancedPolicy(caps.keys,spec["seed"],a if a!="initial" else "plain")
              for a in ARMS if a!="random"}
    if len({state_digest(policies[a]) for a in ("plain","double","initial")})!=1:
        raise ValueError("Matched initial weights differ")
    initial_digests={a:state_digest(p) for a,p in policies.items()}
    encoders={a:digest({k:v for k,v in p.export_state().items() if k.startswith("encoder.")})
              for a,p in policies.items()}
    if len(set(encoders.values()))!=1:
        raise ValueError("Matched encoder initialization differs")
    trainers={a:DQNTrainer(policies[a]) if a=="plain" else Trainer(policies[a]) for a in LEARNED}
    rng=random.Random(spec["seed"])
    samples=[]
    for _ in range(spec["updates"]):
        ids=[rng.randrange(len(rows)) for _ in range(BATCH)]
        samples.append(ids)
        trainers["plain"].update([rows[i] for i in ids])
        for a in ("double","dueling"):
            trainers[a].update([(windows[i],1.) for i in ids])
    for p in policies.values():
        p.network.requires_grad_(False).eval()
    if any(t.updates!=spec["updates"] for t in trainers.values()):
        raise ValueError("Matched optimizer budget differs")
    if any(trainers[a].native_window_steps!=spec["updates"]*BATCH for a in ("double","dueling")):
        raise ValueError("Matched native window budget differs")
    return dict(training=records,replay_transitions=len(rows),replay_bytes=size,
                optimizer_steps=spec["updates"],sampled_transitions=spec["updates"]*BATCH,
                sampling_sha256=digest(samples),initial_sha256=initial_digests,
                initial_encoder_sha256=encoders,
                parameters={a:sum(p.numel() for p in m.network.parameters()) for a,m in policies.items()},
                policy_sha256={a:state_digest(p) for a,p in policies.items()},
                development=_evaluate(spec,policies,"development","identity",root/"development",arms=ARMS)),policies


def _build(spec,root):
    records,policies={},{}
    for game,reps in spec["experiments"].items():
        records[game],policies[game]=[],[]
        for i,rep in enumerate(reps):
            record,group=_build_one(rep,root/game/str(i))
            records[game].append(record)
            policies[game].append(group)
    return dict(scope=spec,games=records,holdout_evaluated=False,promotion=False),policies


def train(root,*,games=("stages","platformer"),episodes=8,steps=16,updates=32,seeds=(7,8,9)):
    spec=scope(games,episodes,steps,updates,seeds)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="cv-play-dueling-train-") as directory:
        payload,_=_build(spec,Path(directory))
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def paired(reports):
    output={}
    for control in ("plain","double","random"):
        diffs=[r["holdout"]["summary"]["dueling"]["mean_reward"]-
               r["holdout"]["summary"][control]["mean_reward"] for r in reports]
        mean=sum(diffs)/len(diffs)
        se=math.sqrt(sum((x-mean)**2 for x in diffs)/(len(diffs)-1)/len(diffs))
        successes=[r["holdout"]["summary"]["dueling"]["positive_terminals"]-
                   r["holdout"]["summary"][control]["positive_terminals"] for r in reports]
        output[control]=dict(deltas=diffs,mean=mean,standard_error=se,
                             positive_terminal_deltas=successes,
                             positive=sum(x>0 for x in diffs),ties=sum(x==0 for x in diffs),
                             negative=sum(x<0 for x in diffs))
    return output


def evaluate(root,ident,*,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit dueling holdout authorization required")
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    fields=("games","episodes","steps","updates","seeds")
    if type(old) is not dict or not set(fields)<=old.keys():
        raise ValueError("Invalid dueling scope")
    spec=scope(*(old[k] for k in fields))
    if spec!=old:
        raise ValueError("Dueling scope or runtime differs")
    output={}
    with TemporaryDirectory(prefix="cv-play-dueling-eval-") as directory:
        scratch=Path(directory)
        actual,groups=_build(spec,scratch/"reconstruct")
        if canonical(actual)!=canonical(stored):
            raise ValueError("Dueling training/development evidence differs")
        for game,reps in spec["experiments"].items():
            reports=[]
            for i,rep in enumerate(reps):
                record=actual["games"][game][i]
                holdout=_evaluate(rep,groups[game][i],"holdout","identity",scratch/"holdout"/game/str(i),arms=ARMS)
                frames={r["initial_frame"] for r in holdout["results"]["random"]}
                training={r["initial_frame"] for r in record["training"]}
                development={r["initial_frame"] for r in record["development"]["results"]["random"]}
                reports.append(dict(seed=rep["seed"],holdout=holdout,development=record["development"],
                    train_overlap=len(frames&training),development_overlap=len(frames&development),
                    replay_transitions=record["replay_transitions"],optimizer_steps=record["optimizer_steps"],
                    sampled_transitions=record["sampled_transitions"],parameters=record["parameters"],
                    initial_encoder_sha256=record["initial_encoder_sha256"],
                    initial_sha256=record["initial_sha256"],policy_sha256=record["policy_sha256"]))
            output[game]=dict(repetitions=reports,paired=paired(reports))
    return dict(artifact=ident,scope=spec,games=output,holdout_evaluated=True,promotion=False,
                qualification_claim=False,cross_game_reward_aggregation=False)


def summary(report):
    return dict(scope={k:report["scope"][k] for k in ("episodes","steps","updates","seeds")},
                games={g:dict(paired=r["paired"],repetitions=[
                    dict(s,holdout=s["holdout"]["summary"],development=s["development"]["summary"])
                    for s in r["repetitions"]]) for g,r in report["games"].items()},
                holdout_evaluated=report["holdout_evaluated"],promotion=False)
