"""Larger public six-genre evaluation with independently reserved seed blocks.

Uses the existing audited candidate selection/reconstruction procedure.
The older qualification and learning-search artifact schemas are unchanged.
"""
from pathlib import Path
import shutil
import tempfile

from . import resources,learning_search
from .qualification_v2 import GAMES
from .reasoning_artifacts import ReasoningArtifacts

KIND="extended-reference-v1"
CONFIGS=(("credit-v1",{}),("td-control-v1",{"alpha":.3}),
         ("dqn-active-v1",{"learning_rate":.003}),
         ("dqn-nstep-v1",{"learning_rate":.003}),
         ("ppo-v1",{"learning_rate":.003}))
MAX_ROWS=3000
MAX_ACTIONS=120000


def scope(games,episodes,steps,repetitions,evaluation_episodes):
    if (type(episodes) is not int or not 8<=episodes<=32
            or type(steps) is not int or not 12<=steps<=40
            or type(repetitions) is not int or not 2<=repetitions<=3
            or type(evaluation_episodes) is not int or not 4<=evaluation_episodes<=8):
        raise ValueError("Invalid extended reference budget")
    spec=learning_search.scope(games,4,steps,1,True,False,False)
    rows=len(games)*len(CONFIGS)*repetitions*(episodes+3*evaluation_episodes)
    held=len(games)*repetitions*evaluation_episodes*3
    if rows>MAX_ROWS or (2*rows+held)*steps>MAX_ACTIONS:
        raise ValueError("Extended reference action/report budget exceeded; reduce games or repetitions")
    widths={"train":episodes,"development":evaluation_episodes,"holdout":evaluation_episodes}
    seeds={split:[base+i*128+j for i in range(repetitions) for j in range(widths[split])]
           for split,base in (("train",180000),("development",100180000),("holdout",200180000))}
    spec.pop("seeds_per_repetition")
    spec.update(schema_version=2,episodes=episodes,repetitions=repetitions,
                evaluation_episodes=evaluation_episodes,split_widths=widths,seeds=seeds,
                configurations=[dict(id=f"e{i:02d}",algorithm=a,hyperparameters=dict(hp))
                                for i,(a,hp) in enumerate(CONFIGS)],
                max_training_development_rows=rows,
                max_train_development_actions=rows*steps,
                max_reconstruction_actions=rows*steps,max_holdout_actions=held*steps,
                max_total_actions=(2*rows+held)*steps,selection="development-only",
                qualification_claim="public-reference-only")
    return spec


def admission(spec,memory_mib=None):
    allocation=resources.plan(resources.discover(cuda=False),episodes=spec["episodes"],
                          workers=1,worker_mib=1024,memory_budget_mib=memory_mib,device="cpu")
    free=shutil.disk_usage(tempfile.gettempdir()).free//(1024**2)
    if free<512:
        raise ValueError("Insufficient extended reference scratch space")
    return dict(allocation,scratch_free_mib=free,min_scratch_mib=512,hard_disk_limit=False)


def _validate_cost(payload,spec):
    games=payload.get("games")
    if type(games) is not dict or set(games)!=set(spec["games"]):
        raise ValueError("Invalid extended reference game report")
    total=0
    for game in games.values():
        cost=game.get("cost") if type(game) is dict else None
        if type(cost) is not dict or set(cost)!={"training_actions","development_actions","optimizer_steps"} or any(
                type(v) is not int or v<0 for v in cost.values()):
            raise ValueError("Invalid extended reference cost")
        total+=cost["training_actions"]+cost["development_actions"]
    if total>spec["max_train_development_actions"]:
        raise ValueError("Extended reference measured action budget differs")


def train(root,*,games=tuple(GAMES),episodes=8,steps=16,repetitions=2,evaluation_episodes=4,memory_mib=None):
    spec=scope(games,episodes,steps,repetitions,evaluation_episodes)
    allocation=admission(spec,memory_mib)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    payload,_,_=learning_search._build(spec)
    _validate_cost(payload,spec)
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload,allocation=allocation)


def evaluate(root,ident,*,authorize=False,memory_mib=None):
    if authorize is not True:
        raise ValueError("Explicit extended reference holdout authorization required")
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    fields=("games","episodes","steps","repetitions","evaluation_episodes")
    if (type(old) is not dict or not set(fields)<=old.keys()
            or set(stored)!={"scope","games","holdout_evaluated","promotion"}
            or stored["holdout_evaluated"] is not False or stored["promotion"] is not False):
        raise ValueError("Invalid extended reference artifact")
    spec=scope(*(old[k] for k in fields))
    if spec!=old:
        raise ValueError("Extended reference scope or runtime differs")
    _validate_cost(stored,spec)
    allocation=admission(spec,memory_mib)
    report=learning_search.evaluate_stored(stored,spec,ident)
    if sum(g["holdout_actions"] for g in report["games"].values())>spec["max_holdout_actions"]:
        raise ValueError("Extended reference holdout action budget differs")
    return dict(report,allocation=allocation,qualification_scope="public-reference-only")


def summary(report):
    result=learning_search.summary(report)
    result["evaluation_episodes"]=report["scope"]["evaluation_episodes"]
    result["max_total_actions"]=report["scope"]["max_total_actions"]
    result["qualification_scope"]="public-reference-only"
    return result
