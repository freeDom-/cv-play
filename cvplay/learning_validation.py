"""Independent multi-repetition online learning validation.

All child native training/development evidence must reconstruct before
any holdout access. No game-specific reward aggregation or selection.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

from . import adaptive_exploration as ae
from .reasoning_artifacts import ReasoningArtifacts,DIGEST
from .storage import canonical

KIND="learning-validation-v1"
GAMES=("stages","platformer","gates","workshop")
FIELDS={"games","episodes","steps","updates","repetitions"}
MAX_ACTIONS=48000


def scope(games,episodes,steps,updates,repetitions):
    if (type(games) not in (list,tuple) or not 1<=len(games)<=2
            or any(type(g) is not str or g not in GAMES for g in games)
            or len(set(games))!=len(games) or type(repetitions) is not int
            or not 2<=repetitions<=3):
        raise ValueError("Invalid learning validation scope")
    bands=list(range(1,repetitions+1))
    seeds=list(range(17,17+repetitions))
    child=ae.scope(games[0],episodes,steps,updates,seeds[0],bands[0])
    stages=len(child["checkpoints"])
    # Original and reconstructed collection, original and reconstructed
    # development, then one authorized holdout for every frozen stage.
    count=len(games)*repetitions
    actions=count*steps*(2*len(ae.LEARNERS)*episodes+
                         3*stages*len(ae.ARMS)*4)
    if actions>MAX_ACTIONS:
        raise ValueError("Learning validation action budget exceeded")
    return dict(schema_version=1,games=sorted(games),episodes=episodes,steps=steps,
                updates=updates,repetitions=repetitions,seed_bands=bands,model_seeds=seeds,
                protocol="adaptive-native-exploration",max_total_actions=actions,
                max_total_optimizer_steps=count*2*len(ae.LEARNERS)*episodes*updates,
                selection="none")


def _path(root,game,index):
    path=root/f"{game}-{index}"
    if root.is_symlink() or path.is_symlink() or path.resolve().parent!=root.resolve():
        raise ValueError("Invalid learning repetition path")
    return path


def _compact(game,index,ident,actual):
    spec=actual["scope"]
    stages=[dict(episodes=s["episodes"],metrics=s["metrics"],
                 development=s["development"]["summary"]) for s in actual["stages"]]
    final=stages[-1]["metrics"]
    cost=dict(collection_actions=sum(m["collection"]["actions"] for m in final.values()),
              development_actions=sum(m["actions"] for s in stages
                                      for m in s["development"].values()),
              optimizer_steps=sum(m["optimizer_steps"] for m in final.values()),
              replay_bytes=sum(m["replay_bytes"] for m in final.values()))
    return dict(game=game,repetition=index,seed=spec["seed"],seed_band=spec["repetition"],
                artifact=ident,training_seeds=spec["training_seeds"],
                evaluation_seeds=spec["seeds"],cost=cost,stages=stages,
                epsilon_history={a:[r["epsilon"] for r in rows] for a,rows in actual["training"].items()})


def _cost(rows,held=False):
    collected=sum(r["cost"]["collection_actions"] for r in rows)
    development=sum(r["cost"]["development_actions"] for r in rows)
    updates=sum(r["cost"]["optimizer_steps"] for r in rows)
    holdout=sum(m["actions"] for r in rows for s in r["stages"]
                for m in s.get("holdout",{}).values())
    factor=2 if held else 1
    return dict(collection_actions=collected*factor,development_actions=development*factor,
                holdout_actions=holdout,optimizer_steps=updates*factor,
                total_actions=(collected+development)*factor+holdout,
                reconstruction_included=held)


def _verify_cost(spec,cost):
    expected=spec["max_total_optimizer_steps"]//(1 if cost["reconstruction_included"] else 2)
    if (cost["total_actions"]>spec["max_total_actions"]
            or cost["optimizer_steps"]!=expected):
        raise ValueError("Learning validation measured budget exceeded")


def train(root,**body):
    spec=scope(**body)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    rows=[]
    for game in spec["games"]:
        for index,(seed,band) in enumerate(zip(spec["model_seeds"],spec["seed_bands"])):
            result=ae.train(_path(root,game,index),game=game,episodes=spec["episodes"],
                            steps=spec["steps"],updates=spec["updates"],seed=seed,repetition=band)
            rows.append(_compact(game,index,result["artifact"],result))
    cost=_cost(rows)
    _verify_cost(spec,cost)
    payload=dict(scope=spec,repetitions=rows,cost=cost,holdout_evaluated=False,promotion=False)
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def _reconstruct(root,stored,scratch):
    old=stored.get("scope")
    if type(old) is not dict or not FIELDS<=old.keys():
        raise ValueError("Invalid learning validation manifest")
    spec=scope(**{k:old[k] for k in FIELDS})
    if canonical(old)!=canonical(spec):
        raise ValueError("Learning validation scope differs")
    expected=[(g,i,s,b) for g in spec["games"]
              for i,(s,b) in enumerate(zip(spec["model_seeds"],spec["seed_bands"]))]
    rows=stored.get("repetitions")
    if type(rows) is not list or len(rows)!=len(expected):
        raise ValueError("Learning repetition count differs")
    compact,groups=[],[]
    for row,(game,index,seed,band) in zip(rows,expected):
        if (type(row) is not dict or row.get("game")!=game
                or type(row.get("repetition")) is not int or row["repetition"]!=index
                or type(row.get("artifact")) is not str or not DIGEST.fullmatch(row["artifact"])):
            raise ValueError("Invalid learning repetition identity")
        path=_path(root,game,index)
        # Reject the wrong child scope before reconstructing any evidence.
        candidate=ReasoningArtifacts(path).load(ae.KIND,row["artifact"])
        desired=ae.scope(game,spec["episodes"],spec["steps"],spec["updates"],seed,band)
        if canonical(candidate.get("scope"))!=canonical(desired):
            raise ValueError("Learning repetition scope differs")
        actual,frozen=ae.rebuild(path,row["artifact"],scratch/f"{game}-{index}")
        compact.append(_compact(game,index,row["artifact"],actual))
        groups.append((actual,frozen))
    payload=dict(scope=spec,repetitions=compact,cost=_cost(compact),
                 holdout_evaluated=False,promotion=False)
    if canonical(payload)!=canonical(stored):
        raise ValueError("Learning validation manifest evidence differs")
    return spec,groups


def _aggregate(spec,rows):
    games={}
    for game in spec["games"]:
        selected=[r for r in rows if r["game"]==game]
        stages=[]
        if len(selected)!=spec["repetitions"] or any(
                [s["episodes"] for s in r["stages"]]!=[s["episodes"] for s in selected[0]["stages"]]
                for r in selected):
            raise ValueError("Learning aggregate repetition scope differs")
        for index,base in enumerate(selected[0]["stages"]):
            arms={}
            for arm in ae.ARMS:
                metrics=[r["stages"][index]["holdout"][arm] for r in selected]
                means=[m["mean_reward"] for m in metrics]
                arms[arm]=dict(mean_of_repetition_means=sum(means)/len(means),
                    repetition_means=means,min_mean=min(means),max_mean=max(means),
                    positive_terminals=sum(m["positive_terminals"] for m in metrics),
                    episodes=sum(m["episodes"] for m in metrics))
            stages.append(dict(episodes=base["episodes"],arms=arms))
        games[game]=stages
    return games


def evaluate(root,ident,*,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit learning validation holdout authorization required")
    root=Path(root)
    stored=ReasoningArtifacts(root).load(KIND,ident)
    output=[]
    with TemporaryDirectory(prefix="cv-play-learning-validation-") as directory:
        scratch=Path(directory)
        spec,groups=_reconstruct(root,stored,scratch/"reconstruct")
        # No holdout action can occur until every child has reconstructed.
        for row,(actual,frozen) in zip(stored["repetitions"],groups):
            held=ae._holdout(actual,frozen,scratch/f"{row['game']}-{row['repetition']}")
            stages=[]
            if [s["episodes"] for s in row["stages"]]!=[s["episodes"] for s in held]:
                raise ValueError("Learning holdout checkpoint scope differs")
            for stage,h in zip(row["stages"],held):
                per_seed={a:[{k:r[k] for k in ("seed","reward","terminal","steps")}
                             for r in rs] for a,rs in h["holdout"]["results"].items()}
                if any([r["seed"] for r in rs]!=row["evaluation_seeds"]["holdout"]
                       for rs in per_seed.values()):
                    raise ValueError("Learning holdout seed order differs")
                stages.append(dict(stage,holdout=h["holdout"]["summary"],per_seed=per_seed,
                    paired_reward_delta=h["paired_reward_delta"],train_overlap=h["train_overlap"],
                    development_overlap=h["development_overlap"]))
            output.append(dict(row,stages=stages))
    cost=_cost(output,held=True)
    _verify_cost(spec,cost)
    return dict(artifact=ident,scope=spec,repetitions=output,cost=cost,
                aggregate=_aggregate(spec,output),holdout_evaluated=True,promotion=False,
                qualification_claim=False)


def summary(report):
    return {k:v for k,v in report.items() if k!="artifact"}


def training_summary(report):
    return summary(report)
