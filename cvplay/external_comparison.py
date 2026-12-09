"""Paired actual Gymnasium experiments, without access to numerical state.

Compare exact visual credit against the same learner with quantized visual
state. Native rewards remain authoritative. No promotion or generalization
claim follows from public seed separation alone.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256

from .actions import capabilities_for
from .benchmarks import RandomBaseline
from .core import Observation
from .credit import CreditPolicy, returns
from .external_games import EXTERNAL_GAMES, HORIZON
from .novelty import fingerprint
from .qualification_v2 import _run
from .reasoning_artifacts import ReasoningArtifacts
from .storage import Profile, canonical

KIND = "external-comparison-v1"
ARMS = ("exact-credit", "coarse-credit")
SEEDS = {split: tuple(range(offset+40000, offset+40016))
         for split, offset in (("train",0),("development",100000000),("holdout",200000000))}


class CoarseCredit(CreditPolicy):
    """Same credit algorithm, replacing only the visual state representation."""
    def state_key(self, obs):
        return fingerprint(obs)


def scope(game, episodes, steps, authorize):
    if authorize is not True:
        raise ValueError("Explicit offline external-game authorization required")
    if type(game) is not str or game not in EXTERNAL_GAMES:
        raise ValueError("Unsupported external game")
    if type(episodes) is not int or not 2 <= episodes <= 16 or type(steps) is not int or not 1 <= steps <= HORIZON:
        raise ValueError("Invalid external comparison budget")
    factory, _ = EXTERNAL_GAMES[game]
    return dict(schema_version=1, game=game, provider=factory.scope(),
                capabilities=capabilities_for(factory).describe(), arms=list(ARMS),
                episodes=episodes, steps=steps,
                seeds={split:list(seeds[:episodes if split=="train" else 4])
                       for split,seeds in SEEDS.items()})


def _digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def _policy(arm, values, seed, training=False):
    return (CreditPolicy if arm=="exact-credit" else CoarseCredit)(values,seed,training=training)


def _fit(spec, arm):
    factory, goal = EXTERNAL_GAMES[spec["game"]]
    values, rows, accepted = {}, [], 0
    observed, represented = set(), set()
    with TemporaryDirectory(prefix="cv-play-external-train-") as directory:
        for index, seed in enumerate(spec["seeds"]["train"]):
            # One ephemeral profile per episode also bounds recording storage.
            profile = Profile(Path(directory)/str(index))
            profile.bind_environment(spec["game"])
            model = _policy(arm, values, seed, training=True)
            row,batch,audit = _run(factory,goal,profile,seed,spec["steps"],
                                   model=model,learn=True,transitions=True)
            expected = [(model.state_key(Observation(t.before,0.)), key,reward,terminal,source)
                        for t,(_,key,reward,terminal,source) in zip(batch,audit)]
            if (len(batch)!=len(audit) or len(model.trials)!=len(batch)
                    or [(t.state,t.action,t.reward,t.terminal,t.source) for t in model.trials]!=expected):
                raise ValueError("External credit feedback differs from recorded frames/outcomes")
            if (not row["terminal"] and row["steps"] != spec["steps"]) or row["reward"] is None:
                raise ValueError("Incomplete external training action budget")
            observed.update((before, key) for before,key,*_ in audit)
            represented.update((t.state,t.action) for t in model.trials)
            estimates = returns(model.trials) if model.trials else None
            if estimates is not None:
                for key,value in estimates:
                    total,count=values.get(key,(0.,0))
                    values[key]=(total+value,count+1)
                accepted+=1
            rows.append(row)
    raw=[[state,action,total,count] for (state,action),(total,count) in sorted(values.items())]
    return values,dict(training=rows, accepted_episodes=accepted, policy_size=len(raw),
                       policy_sha256=_digest(raw),
                       observed_state_actions=len(observed), represented_state_actions=len(represented))


def _summary(rows):
    if any(r["unknown_rewards"] or r["http_requests"] or r["reward"] is None for r in rows):
        raise ValueError("External comparison needs known native outcomes")
    n=len(rows)
    return dict(episodes=n, mean_native_return=sum(r["reward"] for r in rows)/n,
                terminal_rate=sum(r["terminal"] for r in rows)/n,
                positive_terminal_rate=sum(r["terminal"] and r["reward"]>0 for r in rows)/n,
                mean_steps=sum(r["steps"] for r in rows)/n,
                mean_unique_state_actions=sum(r["unique_state_actions"] for r in rows)/n,
                budget_ended=sum(not r["terminal"] for r in rows))


def _evaluate(spec, policies, split):
    factory,goal=EXTERNAL_GAMES[spec["game"]]
    rows={arm:[] for arm in (*ARMS,"random")}
    before=_digest({a:[[s,k,t,n] for (s,k),(t,n) in sorted(policies[a].items())] for a in ARMS})
    with TemporaryDirectory(prefix="cv-play-external-eval-") as directory:
        for index,seed in enumerate(spec["seeds"][split]):
            order=tuple(rows)
            shift=index%len(order)
            for arm in order[shift:]+order[:shift]:
                model=RandomBaseline(seed) if arm=="random" else _policy(arm,policies[arm],seed)
                profile=Profile(Path(directory)/f"{index}-{arm}")
                row,_,_=_run(factory,goal,profile,seed,spec["steps"],model=model)
                if not row["terminal"] and row["steps"]!=spec["steps"]:
                    raise ValueError("External policy did not complete its action budget")
                rows[arm].append(row)
            if len({r[-1]["initial_frame"] for r in rows.values()})!=1:
                raise ValueError("Paired external initial observations differ")
    after=_digest({a:[[s,k,t,n] for (s,k),(t,n) in sorted(policies[a].items())] for a in ARMS})
    if before!=after:
        raise ValueError("Frozen external policy changed during evaluation")
    return dict(split=split,results=rows,summary={a:_summary(r) for a,r in rows.items()})


def _frames(report):
    return {r["initial_frame"] for rows in report["results"].values() for r in rows}


def _build(spec):
    policies,records={},{}
    for arm in ARMS:
        policies[arm],records[arm]=_fit(spec,arm)
    for left,right in zip(*(records[a]["training"] for a in ARMS)):
        if left["initial_frame"]!=right["initial_frame"]:
            raise ValueError("Paired external training observations differ")
    development=_evaluate(spec,policies,"development")
    train_frames={r["initial_frame"] for record in records.values() for r in record["training"]}
    # All arms are preregistered. No winner selection on holdout.
    payload=dict(scope=spec,training=records,development=development,
                 train_development_initial_frame_overlap=len(train_frames & _frames(development)),
                 holdout_evaluated=False,promotion=False)
    return payload,policies,train_frames


def train_comparison(root,game,*,episodes=8,steps=32,authorize=False):
    spec=scope(game,episodes,steps,authorize)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    payload,_,_=_build(spec)
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def evaluate_comparison(root,ident,*,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit offline external-game authorization required")
    payload=ReasoningArtifacts(root).load(KIND,ident)
    old=payload.get("scope")
    if not isinstance(old,dict) or not {"game","episodes","steps"} <= old.keys():
        raise ValueError("Invalid external comparison scope")
    spec=scope(old["game"],old["episodes"],old["steps"],authorize)
    if canonical(old)!=canonical(spec):
        raise ValueError("External comparison runtime or scope changed")
    rebuilt,policies,train_frames=_build(spec)
    if canonical(rebuilt)!=canonical(payload):
        raise ValueError("External training/development evidence differs")
    holdout=_evaluate(spec,policies,"holdout")
    overlap=len((train_frames|_frames(rebuilt["development"])) & _frames(holdout))
    return dict(artifact=ident,scope=spec,holdout=holdout,holdout_evaluated=True,
                development_overlap=rebuilt["train_development_initial_frame_overlap"],
                holdout_initial_frame_overlap=overlap,
                initial_frames_disjoint=not overlap and not rebuilt["train_development_initial_frame_overlap"],
                cross_game_reward_aggregation=False, generalization_claim=False,
                promotion=False)
