"""Fresh-seed replication of the causal context factorial experiment."""
from pathlib import Path
from tempfile import TemporaryDirectory

from . import causal_context as ctx
from .reasoning_artifacts import ReasoningArtifacts
from .storage import canonical

KIND="causal-replication-v1"
MAX_ACTIONS=48000


def scope(game,episodes,steps,updates,repetitions):
    if type(repetitions) is not int or not 2<=repetitions<=3:
        raise ValueError("Invalid causal repetition count")
    experiments=[]
    for i in range(repetitions):
        spec=ctx.scope(game,episodes,steps,updates,31+i)
        offset=i*128
        spec.update(training_seeds=list(range(260000+offset,260000+offset+episodes)),
                    seeds={"development":list(range(100260000+offset,100260004+offset)),
                           "holdout":list(range(200260000+offset,200260004+offset))})
        experiments.append(spec)
    actions=repetitions*steps*(2*episodes+3*len(experiments[0]["checkpoints"])*len(ctx.ARMS)*4)
    if actions>MAX_ACTIONS:
        raise ValueError("Causal replication action budget exceeded")
    return dict(schema_version=1,game=game,episodes=episodes,steps=steps,updates=updates,
                repetitions=repetitions,experiments=experiments,max_total_actions=actions,
                max_total_optimizer_steps=2*repetitions*len(ctx.LEARNERS)*updates,
                selection="none")


def _cost(records,held=False):
    factor=2 if held else 1
    collection=sum(sum(r["steps"] for r in p["training"]) for p in records)*factor
    development=sum(sum(m["actions"] for m in s["development"]["summary"].values())
                    for p in records for s in p["stages"])*factor
    holdout=sum(sum(m["actions"] for m in s.get("holdout",{}).get("summary",{}).values())
                for p in records for s in p["stages"])
    updates=sum(sum(m["updates"] for m in p["stages"][-1]["metrics"].values())
                for p in records)*factor
    return dict(collection_actions=collection,development_actions=development,
                holdout_actions=holdout,total_actions=collection+development+holdout,
                optimizer_steps=updates,reconstruction_included=held)


def _verify_cost(spec,cost):
    expected=spec["max_total_optimizer_steps"]//(1 if cost["reconstruction_included"] else 2)
    if cost["total_actions"]>spec["max_total_actions"] or cost["optimizer_steps"]!=expected:
        raise ValueError("Causal replication measured budget differs")


def _build(spec,root):
    records,frozen=[],[]
    for i,child in enumerate(spec["experiments"]):
        result,policies=ctx._build(child,root/str(i))
        records.append(result)
        frozen.append(policies)
    cost=_cost(records)
    _verify_cost(spec,cost)
    return dict(scope=spec,repetitions=records,cost=cost,holdout_evaluated=False,
                promotion=False),frozen


def train(root,*,game="stages",episodes=4,steps=16,updates=8,repetitions=2):
    spec=scope(game,episodes,steps,updates,repetitions)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="cv-play-causal-replication-") as directory:
        payload,_=_build(spec,Path(directory))
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def _holdout(record,policies,root):
    spec=record["scope"]
    train_frames={r["initial_frame"] for r in record["training"]}
    stages=[]
    controls=None
    if len(record["stages"])!=len(policies) or [s["updates"] for s in record["stages"]]!=spec["checkpoints"]:
        raise ValueError("Causal replication checkpoint scope differs")
    for stage,frozen in zip(record["stages"],policies):
        holdout=ctx._evaluate(spec,frozen,"holdout",root/f"holdout-{stage['updates']}")
        rows=holdout["results"]
        current={a:rows[a] for a in ctx.ARMS if a not in ctx.LEARNERS}
        if controls is not None and current!=controls:
            raise ValueError("Causal replication frozen controls differ")
        controls=current
        if any([r["seed"] for r in v]!=spec["seeds"]["holdout"] for v in rows.values()):
            raise ValueError("Causal replication holdout seeds differ")
        paired={a:[x["reward"]-y["reward"] for x,y in zip(rows[a],rows["single"])]
                for a in ctx.LEARNERS if a!="single"}
        own_initial={a:[x["reward"]-y["reward"] for x,y in zip(rows[a],rows["initial-"+a])]
                     for a in ctx.LEARNERS}
        success=lambda r:int(r["terminal"] and r["reward"]>0)
        own_success={a:[success(x)-success(y) for x,y in zip(rows[a],rows["initial-"+a])]
                     for a in ctx.LEARNERS}
        frames={r["initial_frame"] for r in rows["random"]}
        dev={r["initial_frame"] for r in stage["development"]["results"]["random"]}
        stages.append(dict(stage,holdout=holdout,paired_reward_delta=paired,
                           own_initial_delta=own_initial,own_initial_success_delta=own_success,train_overlap=len(frames&train_frames),
                           development_overlap=len(frames&dev)))
    return dict(record,stages=stages)


def _aggregate(records):
    if not records or any([s["updates"] for s in r["stages"]]!=[s["updates"] for s in records[0]["stages"]] for r in records):
        raise ValueError("Causal aggregate checkpoint scope differs")
    stages=[]
    for index,s in enumerate(records[0]["stages"]):
        arms={}
        for arm in ctx.ARMS:
            metrics=[r["stages"][index]["holdout"]["summary"][arm] for r in records]
            means=[m["mean_reward"] for m in metrics]
            arms[arm]=dict(mean_of_repetition_means=sum(means)/len(means),repetition_means=means,
                           min_mean=min(means),max_mean=max(means),
                           positive_terminals=sum(m["positive_terminals"] for m in metrics),
                           episodes=sum(m["episodes"] for m in metrics))
        stages.append(dict(updates=s["updates"],arms=arms))
    return stages


def evaluate(root,ident,*,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit causal replication holdout authorization required")
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    fields=("game","episodes","steps","updates","repetitions")
    if type(old) is not dict or not set(fields)<=old.keys():
        raise ValueError("Invalid causal replication scope")
    spec=scope(*(old[k] for k in fields))
    if canonical(old)!=canonical(spec):
        raise ValueError("Causal replication scope differs")
    with TemporaryDirectory(prefix="cv-play-causal-replication-eval-") as directory:
        scratch=Path(directory)
        actual,frozen=_build(spec,scratch/"reconstruct")
        if canonical(actual)!=canonical(stored):
            raise ValueError("Causal replication training/development evidence differs")
        # No holdout starts until every fresh-seed repetition reconstructs.
        records=[_holdout(p,policies,scratch/f"held-{i}")
                 for i,(p,policies) in enumerate(zip(actual["repetitions"],frozen))]
    cost=_cost(records,held=True)
    _verify_cost(spec,cost)
    return dict(artifact=ident,scope=spec,repetitions=records,aggregate=_aggregate(records),
                cost=cost,holdout_evaluated=True,promotion=False,qualification_claim=False)


def summary(report):
    records=[]
    for p in report["repetitions"]:
        records.append(dict(seed=p["scope"]["seed"],replay_transitions=p["replay_transitions"],
                            replay_bytes=p["replay_bytes"],
            stages=[dict(updates=s["updates"],metrics=s["metrics"],
                         holdout=s["holdout"]["summary"],
                         per_seed={a:[{k:r[k] for k in ("seed","reward","terminal","steps")}
                                      for r in rows] for a,rows in s["holdout"]["results"].items()},
                         paired_reward_delta=s["paired_reward_delta"],own_initial_delta=s["own_initial_delta"],
                         own_initial_success_delta=s["own_initial_success_delta"],
                         train_overlap=s["train_overlap"],development_overlap=s["development_overlap"])
                    for s in p["stages"]]))
    return dict(scope=report["scope"],repetitions=records,aggregate=report["aggregate"],
                cost=report["cost"],holdout_evaluated=True,promotion=False)
