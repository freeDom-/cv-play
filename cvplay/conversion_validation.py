"""Independent multi-game validation of successful-experience conversion."""
from pathlib import Path
from tempfile import TemporaryDirectory

from . import hybrid_conversion as hc
from .dqn import BATCH
from .learning_validation import _path
from .reasoning_artifacts import ReasoningArtifacts,DIGEST
from .storage import canonical

KIND="success-conversion-validation-v1"
GAMES=("stages","platformer","gates","workshop")
FIELDS={"games","episodes","steps","updates","repetitions"}
MAX_ACTIONS=48000


def scope(games,episodes,steps,updates,repetitions):
    if (type(games) not in (list,tuple) or not 1<=len(games)<=2
            or any(type(g) is not str or g not in GAMES for g in games)
            or len(set(games))!=len(games) or type(repetitions) is not int
            or not 2<=repetitions<=3):
        raise ValueError("Invalid conversion validation scope")
    bands=list(range(1,repetitions+1))
    seeds=list(range(41,41+repetitions))
    child=hc.scope(games[0],episodes,steps,updates,seeds[0],bands[0])
    count=len(games)*repetitions
    actions=count*steps*(2*episodes+3*len(child["checkpoints"])*len(hc.ARMS)*4)
    if actions>MAX_ACTIONS:
        raise ValueError("Conversion validation action budget exceeded")
    return dict(schema_version=1,games=sorted(games),episodes=episodes,steps=steps,
                updates=updates,repetitions=repetitions,seed_bands=bands,model_seeds=seeds,
                protocol="hybrid-success-conversion",max_total_actions=actions,
                max_total_optimizer_steps=2*count*len(hc.LEARNERS)*updates,
                max_total_auxiliary_samples=2*count*updates*BATCH,selection="none")


def _compact(game,index,ident,actual):
    spec=actual["scope"]
    stages=[dict(updates=s["updates"],metrics=s["metrics"],
                 development=s["development"]["summary"]) for s in actual["stages"]]
    final=stages[-1]["metrics"]
    cost=dict(collection_actions=sum(r["steps"] for r in actual["training"]),
              development_actions=sum(m["actions"] for s in stages
                                      for m in s["development"].values()),
              optimizer_steps=sum(m["updates"] for m in final.values()),
              primary_samples=sum(m["sampled"] for m in final.values()),
              auxiliary_samples=final["hybrid"]["aux_sampled"],
              replay_bytes=actual["replay_bytes"])
    expected=spec["updates"]*(len(hc.LEARNERS) if actual["corpus"]["positive_labels"] else len(hc.LEARNERS)-1)
    if (cost["optimizer_steps"]!=expected or cost["primary_samples"]!=expected*BATCH
            or cost["auxiliary_samples"]!=(spec["updates"]*BATCH if actual["corpus"]["positive_labels"] else 0)):
        raise ValueError("Conversion child sample or optimizer accounting differs")
    return dict(game=game,repetition=index,seed=spec["seed"],seed_band=spec["repetition"],
                artifact=ident,training_seeds=spec["training_seeds"],evaluation_seeds=spec["seeds"],
                corpus=actual["corpus"],cost=cost,stages=stages)


def _cost(rows,held=False):
    factor=2 if held else 1
    totals={k:sum(r["cost"][k] for r in rows)*factor for k in
            ("collection_actions","development_actions","optimizer_steps","primary_samples","auxiliary_samples")}
    holdout=sum(m["actions"] for r in rows for s in r["stages"]
                for m in s.get("holdout",{}).values())
    return dict(totals,holdout_actions=holdout,
                total_actions=totals["collection_actions"]+totals["development_actions"]+holdout,
                reconstruction_included=held)


def _verify_cost(spec,cost):
    if (cost["total_actions"]>spec["max_total_actions"]
            or cost["optimizer_steps"]>spec["max_total_optimizer_steps"]
            or cost["auxiliary_samples"]>spec["max_total_auxiliary_samples"]
            or cost["primary_samples"]!=cost["optimizer_steps"]*BATCH):
        raise ValueError("Conversion validation measured budget exceeded")


def train(root,**body):
    spec=scope(**body)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    rows=[]
    for game in spec["games"]:
        for index,(seed,band) in enumerate(zip(spec["model_seeds"],spec["seed_bands"])):
            result=hc.train(_path(root,game,index),game=game,episodes=spec["episodes"],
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
        raise ValueError("Invalid conversion validation manifest")
    spec=scope(**{k:old[k] for k in FIELDS})
    if canonical(old)!=canonical(spec):
        raise ValueError("Conversion validation scope differs")
    expected=[(g,i,s,b) for g in spec["games"]
              for i,(s,b) in enumerate(zip(spec["model_seeds"],spec["seed_bands"]))]
    rows=stored.get("repetitions")
    if type(rows) is not list or len(rows)!=len(expected):
        raise ValueError("Conversion repetition count differs")
    compact,groups=[],[]
    for row,(game,index,seed,band) in zip(rows,expected):
        if (type(row) is not dict or row.get("game")!=game
                or type(row.get("repetition")) is not int or row["repetition"]!=index
                or type(row.get("artifact")) is not str or not DIGEST.fullmatch(row["artifact"])):
            raise ValueError("Invalid conversion repetition identity")
        path=_path(root,game,index)
        child=ReasoningArtifacts(path).load(hc.KIND,row["artifact"])
        desired=hc.scope(game,spec["episodes"],spec["steps"],spec["updates"],seed,band)
        if canonical(child.get("scope"))!=canonical(desired):
            raise ValueError("Conversion repetition scope differs")
        actual,frozen=hc.rebuild(path,row["artifact"],scratch/f"{game}-{index}")
        compact.append(_compact(game,index,row["artifact"],actual))
        groups.append((actual,frozen))
    payload=dict(scope=spec,repetitions=compact,cost=_cost(compact),holdout_evaluated=False,promotion=False)
    if canonical(payload)!=canonical(stored):
        raise ValueError("Conversion validation manifest evidence differs")
    return spec,groups


def _aggregate(spec,rows):
    games={}
    for game in spec["games"]:
        selected=[r for r in rows if r["game"]==game]
        if len(selected)!=spec["repetitions"] or any(
                [s["updates"] for s in r["stages"]]!=[s["updates"] for s in selected[0]["stages"]]
                for r in selected):
            raise ValueError("Conversion aggregate repetition scope differs")
        stages=[]
        for index,base in enumerate(selected[0]["stages"]):
            arms={}
            for arm in hc.ARMS:
                metrics=[r["stages"][index]["holdout"][arm] for r in selected]
                means=[m["mean_reward"] for m in metrics]
                arms[arm]=dict(mean_of_repetition_means=sum(means)/len(means),
                    repetition_means=means,min_mean=min(means),max_mean=max(means),
                    positive_terminals=sum(m["positive_terminals"] for m in metrics),
                    episodes=sum(m["episodes"] for m in metrics))
                if arm in hc.LEARNERS:
                    arms[arm]["trained_repetitions"]=sum(r["stages"][index]["metrics"][arm]["updates"]>0
                                                         for r in selected)
                if arm=="hybrid":
                    arms[arm]["auxiliary_repetitions"]=sum(r["stages"][index]["metrics"][arm]["aux_sampled"]>0
                                                           for r in selected)
            stages.append(dict(updates=base["updates"],arms=arms))
        games[game]=stages
    return games


def evaluate(root,ident,*,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit conversion validation holdout authorization required")
    root=Path(root)
    stored=ReasoningArtifacts(root).load(KIND,ident)
    output=[]
    with TemporaryDirectory(prefix="cv-play-conversion-validation-") as directory:
        scratch=Path(directory)
        spec,groups=_reconstruct(root,stored,scratch/"reconstruct")
        # No holdout starts before every game and repetition reconstructs.
        for row,(actual,frozen) in zip(stored["repetitions"],groups):
            held=hc._holdout(actual,frozen,scratch/f"{row['game']}-{row['repetition']}")
            if [s["updates"] for s in row["stages"]]!=[s["updates"] for s in held]:
                raise ValueError("Conversion holdout checkpoint scope differs")
            stages=[]
            for stage,h in zip(row["stages"],held):
                per_seed={a:[{k:r[k] for k in ("seed","reward","terminal","steps")}
                             for r in rs] for a,rs in h["holdout"]["results"].items()}
                if any([r["seed"] for r in rs]!=row["evaluation_seeds"]["holdout"]
                       for rs in per_seed.values()):
                    raise ValueError("Conversion holdout seed order differs")
                stages.append(dict(stage,holdout=h["holdout"]["summary"],per_seed=per_seed,
                    paired_reward_delta=h["paired_reward_delta"],paired_success_delta=h["paired_success_delta"],
                    train_overlap=h["train_overlap"],development_overlap=h["development_overlap"]))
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
