"""Independent, bounded multi-repetition native transfer comparisons.

All source and target training/development reconstructs before any holdout.
Reserved targets are registered fixtures, not unknown commercial games.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

from . import few_shot_adaptation as adapt, multisource_encoder as multi
from .palette_learning import _trace
from .reasoning_artifacts import ReasoningArtifacts, DIGEST
from .storage import canonical
from .transfer_probe import VARIANTS

KIND="transfer-validation-v1"
GAMES=("platformer","workshop")
SOURCES=("gates","stages")
FIELDS={"games","episodes","steps","updates","repetitions"}
MAX_ACTIONS=48000


def scope(games,episodes,steps,updates,repetitions):
    if (type(games) not in (list,tuple) or not 1<=len(games)<=2
            or any(type(g) is not str or g not in GAMES for g in games)
            or len(set(games))!=len(games)
            or type(episodes) is not int or not 2<=episodes<=8
            or type(steps) is not int or not 4<=steps<=32
            or type(updates) is not int or not 1<=updates<=16
            or type(repetitions) is not int or not 2<=repetitions<=3):
        raise ValueError("Invalid transfer validation budget")
    stages=len({1,max(1,updates//2),updates})
    # Includes original source collection, source reconstruction at target
    # training and at holdout; original/reconstructed target training; both
    # development passes and every held-out variant at every frozen stage.
    actions=len(games)*repetitions*steps*(6*(episodes+2)+2*episodes+
                (2+len(VARIANTS))*stages*len(adapt.ARMS)*4)
    if actions>MAX_ACTIONS:
        raise ValueError("Transfer validation action budget exceeded")
    return dict(schema_version=1,games=sorted(games),episodes=episodes,steps=steps,
                updates=updates,repetitions=repetitions,sources=list(SOURCES),
                model_seeds=[7+i for i in range(repetitions)],
                variants=list(VARIANTS),input_representation="plain",
                max_total_actions=actions,
                max_total_optimizer_steps=len(games)*repetitions*11*updates,
                selection="none")


def _path(root,game,index):
    path=root/f"{game}-{index}"
    if root.is_symlink() or path.is_symlink() or path.resolve().parent!=root.resolve():
        raise ValueError("Invalid transfer repetition path")
    for child in ("source","target"):
        if (path/child).is_symlink() or (path/child).resolve().parent!=path.resolve():
            raise ValueError("Invalid transfer artifact path")
    return path


def _compact_train(game,index,source_id,source,target_id,target):
    return dict(game=game,repetition=index,seed=target["scope"]["seed"],
                source_artifact=source_id,target_artifact=target_id,
                source_cost=target["source_cost"],
                source_training_seeds={g:s["training_seeds"]
                    for g,s in source["scope"]["source_specs"].items()},
                source_development_seeds={g:s["development_collection_seeds"]
                    for g,s in source["scope"]["source_specs"].items()},
                target_training_seeds=target["scope"]["training_seeds"],
                target_evaluation_seeds=target["scope"]["seeds"],
                replay_transitions=target["replay_transitions"],
                replay_bytes=target["replay_bytes"],
                stages=[dict(updates=s["updates"],metrics=s["metrics"],
                             development=s["development"]["summary"])
                        for s in target["stages"]])


def train(root,**body):
    spec=scope(**body)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    rows=[]
    for game in spec["games"]:
        for i,seed in enumerate(spec["model_seeds"]):
            path=_path(root,game,i)
            source=multi.train(path/"source",sources=SOURCES,target=game,
                episodes=spec["episodes"],steps=spec["steps"],updates=spec["updates"],
                seed=seed,repetition=i)
            target=adapt.train(path/"target",path/"source",source["artifact"],
                episodes=spec["episodes"],steps=spec["steps"],updates=spec["updates"],
                seed=seed,repetition=i)
            rows.append(_compact_train(game,i,source["artifact"],source,target["artifact"],target))
    payload=dict(scope=spec,repetitions=rows,holdout_evaluated=False,promotion=False)
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def _reconstruct(root,stored,scratch):
    old=stored.get("scope")
    if type(old) is not dict or not FIELDS<=old.keys():
        raise ValueError("Invalid transfer manifest")
    spec=scope(**{k:old[k] for k in FIELDS})
    if canonical(old)!=canonical(spec):
        raise ValueError("Transfer validation scope differs")
    expected=[(game,i,seed) for game in spec["games"]
              for i,seed in enumerate(spec["model_seeds"])]
    rows=stored.get("repetitions")
    if type(rows) is not list or len(rows)!=len(expected):
        raise ValueError("Transfer repetition count differs")
    actual,groups=[],[]
    for row,(game,i,seed) in zip(rows,expected):
        if (type(row) is not dict or row.get("game")!=game
                or type(row.get("repetition")) is not int or row["repetition"]!=i
                or any(type(row.get(k)) is not str or not DIGEST.fullmatch(row[k])
                       for k in ("source_artifact","target_artifact"))):
            raise ValueError("Invalid transfer repetition identity")
        path=_path(root,game,i)
        source,_=multi.rebuild(path/"source",row["source_artifact"])
        source_spec=multi.scope(SOURCES,game,spec["episodes"],spec["steps"],
                               spec["updates"],seed,"plain",i)
        if canonical(source["scope"])!=canonical(source_spec):
            raise ValueError("Transfer source scope differs")
        target=ReasoningArtifacts(path/"target").load(adapt.KIND,row["target_artifact"])
        target_spec=adapt.scope(source,row["source_artifact"],spec["episodes"],
                               spec["steps"],spec["updates"],seed,i)
        if canonical(target.get("scope"))!=canonical(target_spec):
            raise ValueError("Transfer target scope differs")
        rebuilt,frozen=adapt._build(target_spec,source,scratch/f"{game}-{i}")
        if canonical(rebuilt)!=canonical(target):
            raise ValueError("Transfer target evidence differs")
        actual.append(_compact_train(game,i,row["source_artifact"],source,
                                     row["target_artifact"],rebuilt))
        groups.append((target_spec,rebuilt,frozen))
    payload=dict(scope=spec,repetitions=actual,holdout_evaluated=False,promotion=False)
    if canonical(payload)!=canonical(stored):
        raise ValueError("Transfer manifest evidence differs")
    return spec,groups


def _variant_report(spec,record,policies,variant,root):
    result=adapt._evaluate(spec,policies,"holdout",variant,root,arms=adapt.ARMS)
    train={r["initial_frame"] for r in record["training"]}
    # All stages share the same development seed range and initial frames.
    dev={r["initial_frame"] for s in record["stages"]
         for r in s["development"]["results"]["random"]}
    frames={r["initial_frame"] for r in result["results"]["random"]}
    per_seed={a:[{k:r[k] for k in ("seed","reward","terminal","steps")}
                 for r in rows] for a,rows in result["results"].items()}
    paired={a:[x["reward"]-y["reward"] for x,y in
               zip(per_seed[a],per_seed["scratch"])]
            for a in adapt.LEARNERS if a!="scratch"}
    return dict(summary=result["summary"],per_seed=per_seed,
                paired_reward_delta=paired,train_overlap=len(train&frames),
                development_overlap=len(dev&frames)),result


def evaluate(root,ident,*,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit transfer holdout authorization required")
    root=Path(root)
    stored=ReasoningArtifacts(root).load(KIND,ident)
    output=[]
    with TemporaryDirectory(prefix="cv-play-transfer-validation-") as directory:
        scratch=Path(directory)
        spec,groups=_reconstruct(root,stored,scratch/"reconstruct")
        # No holdout starts until every source and target has reconstructed.
        for row,(target_spec,record,frozen) in zip(stored["repetitions"],groups):
            stages=[]
            controls={}
            for stage,policies in zip(row["stages"],frozen):
                variants={}
                baseline=None
                for variant in VARIANTS:
                    report,raw=_variant_report(target_spec,record,policies,variant,
                        scratch/"holdout"/f"{row['game']}-{row['repetition']}-{stage['updates']}-{variant}")
                    trace=_trace(raw,"random")
                    if baseline is None:
                        baseline=trace
                    elif trace!=baseline:
                        raise ValueError("Transfer renderer changed native random trace")
                    current={a:raw["results"][a] for a in ("initial","initial-transfer","random")}
                    if variant in controls and controls[variant]!=current:
                        raise ValueError("Transfer frozen controls differ")
                    controls[variant]=current
                    variants[variant]=report
                stages.append(dict(stage,variants=variants))
            output.append(dict(row,stages=stages))
    return dict(artifact=ident,scope=spec,repetitions=output,
                holdout_evaluated=True,promotion=False,qualification_claim=False)


def summary(report):
    # Already bounded and numeric; no checkpoint weights or raw images.
    return {k:v for k,v in report.items() if k!="artifact"}


def training_summary(report):
    return summary(report)
