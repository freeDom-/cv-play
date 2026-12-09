"""Paired frozen-policy qualification across independent public reference games."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import __version__ as pillow_version
import sys

from .actions import capabilities_for
from .benchmark_games import TimingPlatformer,ResourceWorkshop,SPLIT_SEEDS
from .benchmarks import RandomBaseline
from .core import Skill
from .discovery import AdaptiveActionModel
from .engine import run_episode
from .qualification_games import LaneRace,TurnQuest,SupplyStrategy
from .reasoning_artifacts import ReasoningArtifacts
from .storage import Profile,canonical
from .tictactoe import TicTacToe

KIND="genre-qualification-v1"
SEEDS={key:tuple(values[:4]) for key,values in SPLIT_SEEDS.items()}
GAMES={
    "board":(TicTacToe,"Achieve a positive outcome"),
    "platformer":(TimingPlatformer,"Reach the flag"),
    "management":(ResourceWorkshop,"Complete the visible objective"),
    "racing":(LaneRace,"Reach the finish"),
    "rpg":(TurnQuest,"Complete the quest"),
    "strategy":(SupplyStrategy,"Deliver three supplies"),
}


def scope(games,steps):
    if (type(games) not in (tuple,list) or not games or len(games)>len(GAMES) or
            any(type(g) is not str or g not in GAMES for g in games) or len(set(games))!=len(games) or
            type(steps) is not int or not 1<=steps<=40):
        raise ValueError("Invalid qualification specification")
    return dict(schema_version=1,games=list(games),steps=steps,train=list(SEEDS["train"]),
                development=list(SEEDS["development"]),public_reference=True,
                renderer=dict(pillow=pillow_version,python=list(sys.version_info[:3])))


def _episode(factory,goal,profile,seed,steps,model=None,skills=(),learn=False):
    env=factory()
    try:
        env.reset(seed)
    except BaseException:
        env.close();raise
    result=asdict(run_episode(env,profile,model,goal,skills=skills,learn=learn,
                               mode="train" if learn else "evaluate",max_steps=steps,
                               expected_capabilities=capabilities_for(factory),refresh_unchanged=True))
    result.pop("session")
    if result["unknown_rewards"] or result["http_requests"]:
        raise ValueError("Qualification requires native offline feedback")
    return dict(result,seed=seed)


def _train(name,steps):
    factory,goal=GAMES[name]
    with TemporaryDirectory(prefix="cv-play-genre-train-") as root:
        profile=Profile(Path(root))
        profile.bind_environment(name)
        model=AdaptiveActionModel()
        rows=[_episode(factory,goal,profile,seed,steps,model=model,learn=True) for seed in SEEDS["train"]]
        raw=[s.to_dict() for s in profile.candidates()]
    return dict(training=rows,skills=raw,policy_sha256=sha256(canonical(raw).encode()).hexdigest())


def _evaluate(name,raw,split,steps):
    if split not in ("development","holdout") or not isinstance(raw,list) or len(raw)>100:
        raise ValueError("Invalid frozen qualification catalog")
    factory,goal=GAMES[name]
    caps=capabilities_for(factory)
    skills=[Skill.parse(item) for item in raw]
    for skill in skills:
        caps.authorize(skill.action)
    rows={name:[] for name in ("empty","candidate","random")}
    with TemporaryDirectory(prefix="cv-play-genre-eval-") as root:
        profile=Profile(Path(root))
        for index,seed in enumerate(SEEDS[split]):
            arms=tuple(rows)
            shift=index%len(arms)
            for arm in arms[shift:]+arms[:shift]:
                row=_episode(factory,goal,profile,seed,steps,skills=skills if arm=="candidate" else (),
                             model=RandomBaseline(seed) if arm=="random" else None)
                rows[arm].append(row)
            if len({arm[-1]["initial_frame"] for arm in rows.values()})!=1:
                raise ValueError("Paired qualification observations differ")
    summary={}
    for arm,values in rows.items():
        native=[r for r in values if r["reward"] is not None]
        summary[arm]=dict(episodes=len(values),native_reward_episodes=len(native),
                          terminal_rate=sum(r["terminal"] for r in values)/len(values),
                          mean_reward=sum(r["reward"] for r in native)/len(native) if native else None,
                          positive_terminal_rate=sum(r["terminal"] and r["reward"] is not None and r["reward"]>0 for r in values)/len(values),
                          mean_steps=sum(r["steps"] for r in values)/len(values),
                          model_calls=sum(r["model_calls"] for r in values),
                          http_requests=sum(r["http_requests"] for r in values))
    return dict(split=split,results=rows,summary=summary)


def _frames(report):
    return {row["initial_frame"] for rows in report["results"].values() for row in rows}


def _pass(report):
    candidate=report["summary"]["candidate"]
    random=report["summary"]["random"]
    return (candidate["native_reward_episodes"]==candidate["episodes"] and
            candidate["terminal_rate"]==1 and candidate["positive_terminal_rate"]>random["positive_terminal_rate"] and
            candidate["mean_reward"] is not None and random["mean_reward"] is not None and
            candidate["mean_reward"]>max(0,random["mean_reward"]))


def train_suite(root,*,games=tuple(GAMES),steps=24):
    spec=scope(games,steps)
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    rows={}
    for name in games:
        row=_train(name,steps)
        report=_evaluate(name,row["skills"],"development",steps)
        overlap=len({r["initial_frame"] for r in row["training"]}&_frames(report))
        rows[name]=dict(row,development=report,train_development_overlap=overlap,
                        development_pass=overlap==0 and _pass(report))
    payload=dict(scope=spec,games=rows,holdout_evaluated=False,promotion=False)
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def evaluate_suite(root,ident):
    payload=ReasoningArtifacts(root).load(KIND,ident)
    spec=payload["scope"]
    games,steps=spec["games"],spec["steps"]
    if (set(payload)!={"scope","games","holdout_evaluated","promotion"} or spec!=scope(games,steps) or
            payload["holdout_evaluated"] is not False or payload["promotion"] is not False or set(payload["games"])!=set(games)):
        raise ValueError("Qualification artifact differs")
    verified={}
    for name in games:
        row=payload["games"][name]
        training=_train(name,steps)
        dev=_evaluate(name,training["skills"],"development",steps)
        train_frames={r["initial_frame"] for r in training["training"]}
        overlap=len(train_frames&_frames(dev))
        expected=dict(training,development=dev,train_development_overlap=overlap,
                      development_pass=overlap==0 and _pass(dev))
        if row!=expected:
            raise ValueError("Qualification training or development evidence differs")
        verified[name]=train_frames|_frames(dev)
    # Validate all candidates before accessing any reserved layout.
    output={}
    for name in games:
        row=payload["games"][name]
        report=_evaluate(name,row["skills"],"holdout",steps)
        held_overlap=len(verified[name]&_frames(report))
        output[name]=dict(development_pass=row["development_pass"],holdout=report,
                          holdout_initial_frame_overlap=held_overlap,
                          qualified=row["development_pass"] and held_overlap==0 and _pass(report))
    return dict(artifact=ident,games=output,qualified_games=sum(r["qualified"] for r in output.values()),
                total_games=len(output),holdout_evaluated=True,promotion=False,
                public_reference=True,cross_game_reward_aggregation=False)
