"""Fresh, bounded development-only hyperparameter search.

All candidate budgets and public split seeds are frozen before collection.
Every game is reconstructed before any holdout access. No cross-game reward
aggregation, GPU or native desktop claims, automatic promotion or arbitrary
provider/environment loading.
"""
from pathlib import Path
import platform
import sys

from PIL import __version__ as pillow_version

from .actions import capabilities_for
from .qualification_v2 import GAMES, NEURAL as QUAL_NEURAL, _fit, _evaluate, _frames, _training_frames, _rank, _pass
from .reasoning_artifacts import ReasoningArtifacts
from .storage import canonical

KIND="learning-search-v1"
SEEDS={split:tuple(range(offset+50_000,offset+50_008))
       for split,offset in (("train",0),("development",100_000_000),("holdout",200_000_000))}
WIDTH=4

# Fixed ordered grid; every configuration within one experiment receives the
# same collection budget, including both TD and planning learning-rate arms.
CLASSICAL=(
    ("credit-v1",{}),
    ("td-control-v1",{"alpha":.1}),("td-control-v1",{"alpha":.3}),
    ("model-based-v1",{"alpha":.1}),("model-based-v1",{"alpha":.3}),
)
NEURAL=(
    ("actor-critic-v1",{}),("dqn-v1",{"learning_rate":.003}),
    ("temporal-control-v1",{"learning_rate":.003}),
    ("temporal-dqn-v1",{"learning_rate":.001}),("temporal-dqn-v1",{"learning_rate":.003}),
    ("ppo-v1",{"learning_rate":.001}),("ppo-v1",{"learning_rate":.003}),
)


def registry(external):
    if type(external) is not bool:
        raise ValueError("Explicit external-game scope required")
    if external:
        from .external_games import EXTERNAL_GAMES
        return EXTERNAL_GAMES
    return GAMES


def scope(games,episodes,steps,repetitions,neural,external,authorize_external):
    if (type(neural) is not bool or type(external) is not bool
            or type(authorize_external) is not bool or external!=authorize_external):
        raise ValueError("Explicit offline external-game authorization required")
    available=registry(external)
    if (type(games) not in (tuple,list) or not games or len(games)>len(available)
            or any(type(g) is not str or g not in available for g in games)
            or len(set(games))!=len(games) or type(episodes) is not int or not 4<=episodes<=8
            or type(steps) is not int or not 1<=steps<=(64 if external else 40)
            or type(repetitions) is not int or not 1<=repetitions<=2):
        raise ValueError("Invalid bounded learning search scope")
    runtime=dict(python=list(sys.version_info[:3]),pillow=pillow_version,device="cpu",
                 platform=sys.platform,machine=platform.machine())
    if neural:
        try:
            import torch
        except ModuleNotFoundError as exc:
            if exc.name!="torch":
                raise
            raise ValueError("Install cv-play[neural] for neural search") from None
        runtime.update(torch=str(torch.__version__),threads=torch.get_num_threads(),
                       interop_threads=torch.get_num_interop_threads())
    configs=[dict(id=f"c{i:02d}",algorithm=algorithm,hyperparameters=dict(hp))
             for i,(algorithm,hp) in enumerate(CLASSICAL+(NEURAL if neural else ()))]
    return dict(schema_version=1,games=list(games),episodes=episodes,steps=steps,
                repetitions=repetitions,neural=neural,external=external,
                seeds_per_repetition=WIDTH,
                seeds={split:list(values[:WIDTH*repetitions]) for split,values in SEEDS.items()},
                configurations=configs,runtime=runtime,
                capabilities={g:capabilities_for(available[g][0]).describe() for g in games},
                providers={g:available[g][0].scope() for g in games} if external else {},
                public_reference=not external,holdout_used_for_selection=False)


def _cost(run,algorithm):
    return dict(training_actions=sum(row["steps"] for row in run["training"]),
                development_actions=sum(row["steps"] for rows in run["development"]["results"].values()
                                        for row in rows),
                optimizer_steps=run.get("ppo",{}).get("optimizer_steps",run["updates"])
                                if algorithm in QUAL_NEURAL else 0)


def _complete_native(rows,steps):
    return bool(rows) and all(row["reward"] is not None and not row["unknown_rewards"]
                              and not row["http_requests"]
                              and (row["terminal"] or row["steps"]==steps)
                              for row in rows)


def _external_rank(runs):
    summaries=[r["development"]["summary"]["candidate"] for r in runs]
    return (sum(s["mean_reward"] if s["mean_reward"] is not None else -1e12 for s in summaries),
            sum(s["terminal_rate"] for s in summaries))


def build_game(name,spec):
    available=registry(spec["external"])
    candidates,policies={},{}
    paired={}
    paired_training={}
    for config in spec["configurations"]:
        ident,algorithm=config["id"],config["algorithm"]
        reports,frozen_runs=[],[]
        for repetition in range(spec["repetitions"]):
            frozen,row=_fit(name,algorithm,spec,repetition,registry=available,
                            hyperparameters=config["hyperparameters"])
            if frozen is None:
                reports.append(row)
                continue
            train_identity=[(r["seed"],r["initial_frame"]) for r in row["training"]]
            if repetition in paired_training and paired_training[repetition]!=train_identity:
                raise ValueError("Learning search paired training initial observations differ")
            paired_training[repetition]=train_identity
            development=_evaluate(name,frozen,spec,repetition,"development",registry=available)
            baselines={arm:development["results"][arm] for arm in ("empty","random")}
            if repetition in paired and paired[repetition]!=baselines:
                raise ValueError("Learning search paired development baselines differ")
            paired[repetition]=baselines
            complete=(_complete_native(row["training"],spec["steps"]) and
                      _complete_native(development["results"]["candidate"],spec["steps"]) and
                      _complete_native(development["results"]["random"],spec["steps"]))
            row=dict(row,development=development,complete_native=complete)
            row["cost"]=_cost(row,algorithm)
            reports.append(row)
            frozen_runs.append(frozen)
        candidates[ident]=reports
        if len(frozen_runs)==spec["repetitions"] and all(r["complete_native"] for r in reports):
            policies[ident]=frozen_runs
    all_runs=[run for runs in candidates.values() for run in runs if run["status"]=="trained"]
    training={frame for run in all_runs for frame in _training_frames(run)}
    seen=set(training)
    for run in all_runs:
        frames=_frames(run["development"])
        overlap=len(training & frames)
        run.update(train_development_overlap=overlap,
                   development_pass=run["complete_native"] and not spec["external"] and overlap==0 and _pass(run["development"]))
        seen.update(frames)
    rank=_external_rank if spec["external"] else _rank
    selected=max(policies,key=lambda ident:rank(candidates[ident])) if policies else None
    cost={k:sum(r["cost"][k] for r in all_runs)
          for k in ("training_actions","development_actions","optimizer_steps")}
    return dict(candidates=candidates,selected=selected,cost=cost),policies.get(selected,[]),seen


def _build(spec):
    records,policies,seen={},{},{}
    for game in spec["games"]:
        records[game],policies[game],seen[game]=build_game(game,spec)
    return dict(scope=spec,games=records,holdout_evaluated=False,promotion=False),policies,seen


def train(root,*,games,episodes=4,steps=24,repetitions=1,neural=False,external=False,authorize_external=False):
    spec=scope(games,episodes,steps,repetitions,neural,external,authorize_external)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    payload,_,_=_build(spec)
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def evaluate(root,ident,*,authorize_external=False):
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    required={"games","episodes","steps","repetitions","neural","external"}
    if (set(stored)!={"scope","games","holdout_evaluated","promotion"}
            or type(old) is not dict or not required<=old.keys()
            or stored["holdout_evaluated"] is not False or stored["promotion"] is not False):
        raise ValueError("Invalid frozen learning search")
    spec=scope(old["games"],old["episodes"],old["steps"],old["repetitions"],old["neural"],
               old["external"],authorize_external)
    if spec!=old:
        raise ValueError("Learning search scope or runtime differs")
    return evaluate_stored(stored,spec,ident)


def evaluate_stored(stored,spec,ident):
    payload,policies,seen=_build(spec)
    if canonical(payload)!=canonical(stored):
        raise ValueError("Learning search training/development evidence differs")
    # ALL candidates and all games reconstructed above, before ANY holdout.
    output={}
    available=registry(spec["external"])
    configs={c["id"]:c for c in spec["configurations"]}
    for game in spec["games"]:
        record=payload["games"][game]
        selected=record["selected"]
        reports=[]
        for repetition,frozen in enumerate(policies[game]):
            holdout=_evaluate(game,frozen,spec,repetition,"holdout",registry=available)
            overlap=len(seen[game]&_frames(holdout))
            dev=record["candidates"][selected][repetition]
            complete=(_complete_native(holdout["results"]["candidate"],spec["steps"]) and
                      _complete_native(holdout["results"]["random"],spec["steps"]))
            reports.append(dict(holdout=holdout,holdout_initial_frame_overlap=overlap,
                                train_development_overlap=dev["train_development_overlap"],
                                complete_native=complete,development_pass=dev["development_pass"],
                                qualified=(None if spec["external"] else complete and
                                           dev["development_pass"] and overlap==0 and _pass(holdout))))
        holdout_actions=sum(row["steps"] for r in reports for rows in r["holdout"]["results"].values() for row in rows)
        output[game]=dict(selected=configs.get(selected),cost=record["cost"],repetitions=reports,
                          reconstruction_cost=record["cost"],holdout_actions=holdout_actions,
                          selection_reason=None if selected is not None else "no-complete-supported-candidate",
                          qualified=(None if spec["external"] else
                                     bool(reports) and all(r["qualified"] for r in reports)))
    return dict(artifact=ident,scope=spec,games=output,total_games=len(output),
                qualified_games=None if spec["external"] else sum(r["qualified"] for r in output.values()),
                holdout_evaluated=all(len(r["repetitions"])==spec["repetitions"] for r in output.values()),
                promotion=False,cross_game_reward_aggregation=False,
                generalization_claim=False)


def summary(report):
    """Compact CI release evidence, retaining negative outcomes and costs."""
    return dict(external=report["scope"]["external"],episodes=report["scope"]["episodes"],
                steps=report["scope"]["steps"],repetitions=report["scope"]["repetitions"],
                total_games=report["total_games"],qualified_games=report["qualified_games"],
                holdout_evaluated=report["holdout_evaluated"],promotion=report["promotion"],
                games={game:dict(selected=row["selected"],cost=row["cost"],reconstruction_cost=row["reconstruction_cost"],
                    holdout_actions=row["holdout_actions"],qualified=row["qualified"],
                    holdout=[dict(candidate=r["holdout"]["summary"]["candidate"],
                                  random=r["holdout"]["summary"]["random"],
                                  overlap=r["holdout_initial_frame_overlap"],
                                  train_development_overlap=r["train_development_overlap"],
                                  complete_native=r["complete_native"],development_pass=r["development_pass"]) for r in row["repetitions"]])
                    for game,row in report["games"].items()})
