"""Predeclared progressive offline curriculum and frozen learning curves.

A shared deterministic native training collection feeds continual replay and
a freshly initialized stage-only control. Evaluation uses the same fixed
action budget at every checkpoint, never tunes the schedule from holdout,
and does not turn a positive result into policy promotion.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

from .actions import capabilities_for
from .algorithms import create_algorithm
from .benchmarks import RandomBaseline
from .continual_dqn import ContinualDQN,MAX_ADVANCE,_read_session,_runtime as continual_runtime
from .dqn_resume import _runtime as optimizer_runtime
from .neural import validate_seed
from .neural_training import GAMES,state_digest
from .qualification_v2 import _run
from .reasoning_artifacts import ReasoningArtifacts
from .semantic_memory import ReadOnlySource,digest
from .storage import Profile,canonical

KIND="longitudinal-curriculum-v1"
GAMES_ALLOWED=("stages","gates","platformer","workshop")
ARMS=("continual","fresh","initial","random")
TRAIN_BASE=70000
EVAL_SEEDS={"development":tuple(range(100070000,100070004)),
            "holdout":tuple(range(200070000,200070004))}
MAX_STAGES=4
MAX_STAGE_EPISODES=8
MAX_STAGE_UPDATES=32


def scope(games,horizons,episodes,updates,seed):
    validate_seed(seed)
    if (type(games) not in (tuple,list) or not games or len(games)>len(GAMES_ALLOWED)
            or any(type(g) is not str or g not in GAMES_ALLOWED for g in games)
            or len(set(games))!=len(games)
            or type(horizons) not in (tuple,list) or not 2<=len(horizons)<=MAX_STAGES
            or any(type(v) is not int or not 1<=v<=64 for v in horizons)
            or any(a>=b for a,b in zip(horizons,horizons[1:]))
            or type(episodes) is not int or not 2<=episodes<=MAX_STAGE_EPISODES
            or type(updates) is not int or not 1<=updates<=MAX_STAGE_UPDATES):
        raise ValueError("Invalid bounded longitudinal curriculum")
    return dict(schema_version=1,games=list(games),seed=seed,
                stages=[dict(horizon=h,episodes=episodes,updates=updates,
                             seeds=list(range(TRAIN_BASE+i*MAX_STAGE_EPISODES,
                                              TRAIN_BASE+i*MAX_STAGE_EPISODES+episodes)))
                        for i,h in enumerate(horizons)],
                evaluation_steps=horizons[-1],
                evaluation_seeds={k:list(v) for k,v in EVAL_SEEDS.items()},
                runtime=dict(continual=continual_runtime(),optimizer=optimizer_runtime()),
                capabilities={g:capabilities_for(GAMES[g][0]).describe() for g in games},
                arms=list(ARMS),schedule="predeclared-increasing-horizon",
                training_collection="shared-seeded-random",
                holdout_used_for_selection=False)


def _complete(row,steps):
    return (row["reward"] is not None and not row["unknown_rewards"]
            and not row["http_requests"] and 1<=row["steps"]<=steps
            and (row["terminal"] or row["steps"]==steps))


def _collect(profile,game,stage):
    factory,goal=GAMES[game]
    sessions,records=[],[]
    for seed in stage["seeds"]:
        row,batch,_=_run(factory,goal,profile,seed,stage["horizon"],
                         model=RandomBaseline(seed),learn=True,transitions=True)
        if not _complete(row,stage["horizon"]) or len(batch)!=row["steps"]:
            raise ValueError("Incomplete native curriculum trajectory")
        scope_,_,verified=_read_session(ReadOnlySource(profile.root),batch[0].session)
        if scope_["environment"]!=game or batch!=verified:
            raise ValueError("Curriculum collection differs from verified replay")
        sessions.append(batch[0].session)
        records.append(dict(row,trajectory_sha256=digest([
            {k:v for k,v in t.describe().items() if k!="session"} for t in batch])))
    return sessions,records


def _advance(run,source,updates):
    left=updates
    while left:
        count=min(left,MAX_ADVANCE)
        state=run.advance(source,updates=count)
        left-=count
    if not state["stage_complete"]:
        raise ValueError("Curriculum stage did not reach its update boundary")
    return state


def _frozen(run,status):
    _,_,ident,meta,trainer,_=run._load()
    if (ident!=status["optimizer_sha256"] or meta["cursor"]!=status["target_updates"]
            or state_digest(trainer.policy)!=status["policy_sha256"]):
        raise ValueError("Curriculum checkpoint changed")
    policy=trainer.policy
    policy.network.requires_grad_(False).eval()
    return policy


def _summary(rows):
    if not rows or any(row["reward"] is None for row in rows):
        raise ValueError("Missing native longitudinal outcomes")
    return dict(episodes=len(rows),mean_reward=sum(row["reward"] for row in rows)/len(rows),
                positive_terminals=sum(row["terminal"] and row["reward"]>0 for row in rows),
                terminal_episodes=sum(row["terminal"] for row in rows),
                actions=sum(row["steps"] for row in rows))


def _evaluate(game,policies,spec,split,root):
    if split not in EVAL_SEEDS:
        raise ValueError("Invalid longitudinal evaluation split")
    factory,goal=GAMES[game]
    before={arm:state_digest(policies[arm]) for arm in ARMS if arm!="random"}
    rows={arm:[] for arm in ARMS}
    for index,seed in enumerate(spec["evaluation_seeds"][split]):
        order=ARMS[index%len(ARMS):]+ARMS[:index%len(ARMS)]
        for arm in order:
            profile=Profile(root/f"{index}-{arm}")
            row,_,_=_run(factory,goal,profile,seed,spec["evaluation_steps"],
                         model=RandomBaseline(seed) if arm=="random" else policies[arm])
            if not _complete(row,spec["evaluation_steps"]):
                raise ValueError("Incomplete native longitudinal evaluation")
            rows[arm].append(row)
        if len({rows[arm][-1]["initial_frame"] for arm in ARMS})!=1:
            raise ValueError("Longitudinal paired initial observations differ")
    if before!={arm:state_digest(policies[arm]) for arm in before}:
        raise ValueError("Frozen longitudinal policy changed during evaluation")
    return dict(results=rows,summary={a:_summary(r) for a,r in rows.items()})


def _build_game(game,spec,root):
    source=Profile(root/"source")
    source.bind_environment(game)
    all_sessions,all_rows=[],[]
    for stage in spec["stages"]:
        sessions,rows=_collect(source,game,stage)
        all_sessions.append(sessions)
        all_rows.append(rows)
    train_frames={r["initial_frame"] for stage in all_rows for r in stage}
    caps=capabilities_for(GAMES[game][0])
    initial=create_algorithm("neural-v1",keys=caps.keys,seed=spec["seed"],device="cpu")
    initial.network.requires_grad_(False).eval()
    continual=None
    records,policies=[],[]
    prior_controls=None
    for i,(stage,sessions,rows) in enumerate(zip(spec["stages"],all_sessions,all_rows)):
        if continual is None:
            continual=ContinualDQN.create(root/"continual",source.root,sessions,
                                          updates=stage["updates"],seed=spec["seed"])
        else:
            continual.append(source.root,sessions,updates=stage["updates"])
        fresh=ContinualDQN.create(root/f"fresh-{i}",source.root,sessions,
                                  updates=stage["updates"],seed=spec["seed"])
        cs=_advance(continual,source.root,stage["updates"])
        fs=_advance(fresh,source.root,stage["updates"])
        if (cs["metadata"]["cursor"]!=sum(s["updates"] for s in spec["stages"][:i+1])
                or fs["metadata"]["cursor"]!=stage["updates"]
                or i==0 and cs["optimizer_sha256"]!=fs["optimizer_sha256"]):
            raise ValueError("Longitudinal optimizer control differs")
        frozen=dict(continual=_frozen(continual,cs),fresh=_frozen(fresh,fs),initial=initial)
        dev=_evaluate(game,frozen,spec,"development",root/f"dev-{i}")
        controls={a:dev["results"][a] for a in ("initial","random")}
        if prior_controls is not None and prior_controls!=controls:
            raise ValueError("Longitudinal fixed development controls differ")
        prior_controls=controls
        overlap=len(train_frames & {r["initial_frame"] for r in dev["results"]["random"]})
        records.append(dict(stage=i+1,training=rows,
                            training_actions=sum(r["steps"] for r in rows),
                            continual=dict(policy_sha256=cs["policy_sha256"],
                                           optimizer_sha256=cs["optimizer_sha256"],
                                           optimizer_steps=cs["metadata"]["cursor"],
                                           replay_transitions=cs["replay_transitions"]),
                            fresh=dict(policy_sha256=fs["policy_sha256"],
                                       optimizer_sha256=fs["optimizer_sha256"],
                                       optimizer_steps=fs["metadata"]["cursor"],
                                       replay_transitions=fs["replay_transitions"]),
                            development=dev,train_development_initial_overlap=overlap))
        policies.append(frozen)
    return dict(initial_sha256=state_digest(initial),stages=records),policies,train_frames


def _build(spec,root):
    reports,policies,frames={},{},{}
    for game in spec["games"]:
        reports[game],policies[game],frames[game]=_build_game(game,spec,root/game)
    return dict(scope=spec,games=reports,holdout_evaluated=False,promotion=False),policies,frames


def train(root,*,games=("stages","platformer"),horizons=(8,16,24),episodes=4,updates=8,seed=7):
    spec=scope(games,horizons,episodes,updates,seed)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="cv-play-longitudinal-train-") as directory:
        payload,_,_=_build(spec,Path(directory))
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def evaluate(root,ident):
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    if (type(old) is not dict or set(stored)!={"scope","games","holdout_evaluated","promotion"}
            or stored["holdout_evaluated"] is not False or stored["promotion"] is not False
            or not {"games","seed","stages"}<=set(old)
            or type(old.get("stages")) is not list or not 2<=len(old["stages"])<=MAX_STAGES
            or any(type(s) is not dict or set(s)!={"horizon","episodes","updates","seeds"}
                   for s in old["stages"])):
        raise ValueError("Invalid frozen longitudinal experiment")
    stages=old["stages"]
    spec=scope(old["games"],[s["horizon"] for s in stages],
               stages[0]["episodes"],stages[0]["updates"],old["seed"])
    if spec!=old:
        raise ValueError("Longitudinal curriculum scope or runtime differs")
    output={}
    with TemporaryDirectory(prefix="cv-play-longitudinal-eval-") as directory:
        scratch=Path(directory)
        rebuilt,policies,frames=_build(spec,scratch/"reconstruct")
        if canonical(rebuilt)!=canonical(stored):
            raise ValueError("Longitudinal training/development evidence differs")
        # No game or stage may reach holdout until all have reconstructed.
        for game in spec["games"]:
            records=[]
            controls=None
            dev_frames={r["initial_frame"] for stage in rebuilt["games"][game]["stages"]
                        for r in stage["development"]["results"]["random"]}
            for i,frozen in enumerate(policies[game]):
                report=_evaluate(game,frozen,spec,"holdout",scratch/f"holdout-{game}-{i}")
                actual={a:report["results"][a] for a in ("initial","random")}
                if controls is not None and actual!=controls:
                    raise ValueError("Longitudinal fixed holdout controls differ")
                controls=actual
                test_frames={r["initial_frame"] for r in report["results"]["random"]}
                records.append(dict(stage=i+1,holdout=report,
                    train_holdout_initial_overlap=len(frames[game]&test_frames),
                    development_holdout_initial_overlap=len(dev_frames&test_frames)))
            output[game]=records
    return dict(artifact=ident,scope=spec,training=rebuilt["games"],games=output,
                holdout_evaluated=True,promotion=False,qualification_claim=False,
                cross_game_reward_aggregation=False)


def summary(report):
    result={}
    for game,rows in report["games"].items():
        stages=report["training"][game]["stages"]
        result[game]=[dict(stage=r["stage"],training_actions=t["training_actions"],
                           continual_updates=t["continual"]["optimizer_steps"],
                           fresh_updates=t["fresh"]["optimizer_steps"],
                           fresh_total_updates=sum(s["fresh"]["optimizer_steps"] for s in stages[:r["stage"]]),
                           cumulative_collection_actions=sum(s["training_actions"] for s in stages[:r["stage"]]),
                           continual_replay=t["continual"]["replay_transitions"],
                           fresh_replay=t["fresh"]["replay_transitions"],
                           development=t["development"]["summary"],
                           holdout=r["holdout"]["summary"],
                           train_development_overlap=t["train_development_initial_overlap"],
                           train_holdout_overlap=r["train_holdout_initial_overlap"],
                           development_holdout_overlap=r["development_holdout_initial_overlap"])
                      for t,r in zip(stages,rows)]
    return dict(games=result,stages=report["scope"]["stages"],
                evaluation_steps=report["scope"]["evaluation_steps"],
                holdout_evaluated=report["holdout_evaluated"],promotion=False,
                qualification_claim=False)
