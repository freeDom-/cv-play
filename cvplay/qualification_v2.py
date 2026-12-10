"""Versioned, repeated, development-selected public reference comparisons.

No live input, remote models, promotion or game-state access by policies.
The v1 suite remains unchanged. V2 artifacts pin exact reproducible policy
digests; evaluation reconstructs and verifies all training/development
evidence before accessing any holdout seed.
"""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

from PIL import __version__ as pillow_version

from .actions import capabilities_for
from .active_collection import ALGORITHMS as ACTIVE
from .algorithms import create_algorithm
from .benchmarks import RandomBaseline
from .core import Skill
from .credit import CreditPolicy, returns
from .engine import run_episode
from .qualification import GAMES as V1_GAMES, _pass
from .reasoning_artifacts import ReasoningArtifacts
from .storage import Profile, canonical
from .tictactoe import TicTacToe

KIND = "genre-qualification-v2"
CLASSICAL = ("finite-v1", "adaptive-v1", "relative-v1", "credit-v1")
TEMPORAL = ("temporal-dqn-v1", "temporal-control-v1")
NEURAL = ("dqn-v1", "actor-critic-v1", "dqn-nstep-v1", "ppo-v1") + TEMPORAL + ACTIVE
DQN_ALGORITHMS = ("dqn-v1", "dqn-nstep-v1") + TEMPORAL + ACTIVE
RELATIONAL = ("relational-v1", "relational-transfer-v1")
MODEL_BASED = ("model-based-v1", "td-control-v1")
ALGORITHMS = CLASSICAL + NEURAL + ("novelty-v1",) + RELATIONAL + MODEL_BASED


class OpeningBoard(TicTacToe):
    """Same rules, disjoint legal two-ply openings for each public split."""

    def reset(self, seed):
        super().reset(seed)
        group = min(seed // 100_000_000, 2)
        first = self.rng.choice(tuple(range(group * 3, group * 3 + 3)))
        second = self.rng.choice(tuple(i for i in range(9) if i != first))
        self.board[first], self.board[second] = "X", "O"


GAMES = dict(V1_GAMES, board=(OpeningBoard, V1_GAMES["board"][1]))
# New public seed ranges, not the previously inspected v1 ranges.
SEEDS = {split: tuple(range(offset + 10_000, offset + 10_006))
         for split, offset in (("train", 0), ("development", 100_000_000),
                               ("holdout", 200_000_000))}


def _digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def scope(games, algorithms, episodes, steps, repetitions):
    for items, options in ((games, GAMES), (algorithms, ALGORITHMS)):
        if (type(items) not in (tuple, list) or not items or
                any(type(x) is not str or x not in options for x in items)
                or len(set(items)) != len(items)):
            raise ValueError("Invalid comparison selection")
    if (type(episodes) is not int or not 2 <= episodes <= 16
            or type(steps) is not int or not 1 <= steps <= 40
            or type(repetitions) is not int or not 1 <= repetitions <= 3):
        raise ValueError("Invalid comparison budget")
    runtime = dict(python=list(sys.version_info[:3]), pillow=pillow_version)
    if any(a in NEURAL for a in algorithms):
        try:
            import torch
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            raise ValueError("Install cv-play[neural] for neural comparison") from None
        runtime.update(torch=str(torch.__version__), threads=torch.get_num_threads(),
                       interop_threads=torch.get_num_interop_threads())
    return dict(schema_version=2, games=list(games), algorithms=list(algorithms),
                episodes=episodes, steps=steps, repetitions=repetitions,
                runtime=runtime, public_reference=True,
                capabilities={name: capabilities_for(GAMES[name][0]).describe() for name in games},
                seeds={split: list(seeds[:2 * repetitions]) for split, seeds in SEEDS.items()})


def _seeds(spec, split, repetition):
    width = spec.get("split_widths",{}).get(split,spec.get("seeds_per_repetition",2))
    return spec["seeds"][split][width * repetition:width * (repetition + 1)]


def _run(factory, goal, profile, seed, steps, *, model=None, skills=(), learn=False,
         transitions=False):
    env = factory()
    try:
        env.reset(seed)
    except BaseException:
        env.close()
        raise
    result = run_episode(env, profile, model, goal, skills=skills, learn=learn,
                         mode="train" if learn else "evaluate", max_steps=steps,
                         expected_capabilities=capabilities_for(factory), refresh_unchanged=True)
    if result.unknown_rewards or result.http_requests:
        raise ValueError("Comparison requires native offline feedback")
    path = profile.root / "sessions" / result.session
    events = [json.loads(line) for line in (path / "events.jsonl").read_text(
        encoding="utf-8").splitlines()]
    requests = [e for e in events if e["event"] == "action_request"]
    outcomes = [e for e in events if e["event"] == "action_result"]
    if len(requests) != result.steps or len(outcomes) != result.steps:
        raise ValueError("Incomplete comparison recording")
    states = {result.initial_frame}
    actions = set()
    pairs = set()
    replay = []
    audit = []
    previous = result.initial_frame
    for i, (request, outcome) in enumerate(zip(requests, outcomes)):
        if (request["step"] != i or outcome["step"] != i
                or outcome["reward_source"] != "native" or outcome["reward"] is None):
            raise ValueError("Invalid comparison evidence")
        before, after = request["before"][:-4], outcome["after"][:-4]
        key = request["key"]
        if before != previous or (outcome["terminal"] and i != result.steps - 1):
            raise ValueError("Noncontiguous comparison trajectory")
        previous = after
        audit.append((before, key, outcome["reward"], outcome["terminal"], "native"))
        states.update((before, after))
        actions.add(key)
        pairs.add((before, key))
        if transitions:
            from .replay import Transition, _frame
            replay.append(Transition(result.session, i,
                                     _frame(path, request["before"], before),
                                     _frame(path, outcome["after"], after), key,
                                     outcome["reward"], "native", outcome["terminal"]))
    if (sum(o["reward"] for o in outcomes) != (result.reward or 0)
            or bool(outcomes and outcomes[-1]["terminal"]) != result.terminal):
        raise ValueError("Comparison result differs from recorded outcomes")
    row = asdict(result)
    del row["session"]
    stop = next((e["reason"] for e in events if e["event"] == "stop"), None)
    row.update(seed=seed, unique_frames=len(states), unique_actions=len(actions),
               unique_state_actions=len(pairs), abstained=stop in ("no unambiguous skill", "agent stopped"),
               stop_reason=stop or ("terminal" if result.terminal else "step_budget"))
    return row, replay, audit


def _fit(name, algorithm, spec, repetition, *, registry=None, hyperparameters=None):
    factory, goal = (GAMES if registry is None else registry)[name]
    hp = {} if hyperparameters is None else hyperparameters
    allowed = ({"learning_rate"} if algorithm in DQN_ALGORITHMS + ("ppo-v1",) else
               {"alpha"} if algorithm in MODEL_BASED else set())
    if (type(hp) is not dict or set(hp)-allowed or
            any(type(v) not in (int,float) or not 0<v<=(1. if k=="alpha" else .01) for k,v in hp.items())):
        raise ValueError("Invalid comparison hyperparameters")
    caps = capabilities_for(factory)
    steps, episodes = spec["steps"], spec["episodes"]
    seeds = _seeds(spec, "train", repetition)
    if algorithm in DQN_ALGORITHMS and (caps.extended or not caps.keys):
        return None, dict(status="unsupported", reason="DQN requires key-only capabilities")
    if algorithm in MODEL_BASED and (caps.extended or not caps.keys or len(caps.keys)>32):
        return None, dict(status="unsupported", reason="Model-based comparison requires key-only capabilities")
    rows, updates = [], 0
    values = {}
    source_report = None
    source_values = {}
    source_proposals = 0
    source_blocked = set()
    if algorithm in RELATIONAL:
        from .relational_learning import RelationalPolicy, learn_values, snapshot, restore_values
        if algorithm == "relational-transfer-v1":
            # Select a distinct source by fixed registry order and exact scope,
            # never from target development or holdout results.
            source = next((other for other in GAMES if other != name and
                           capabilities_for(GAMES[other][0]) == caps), None)
            if source is None:
                return None, dict(status="unsupported", reason="No distinct source with exact action scope")
            frozen_source, source_row = _fit(source, "relational-v1", spec, repetition)
            source_values = restore_values(frozen_source[1])
            source_report = dict(game=source, **source_row)
    rng = random.Random(30_000 + repetition)
    if algorithm in MODEL_BASED:
        from .model_based_rl import Learner
        policy = Learner(caps,planning=algorithm == MODEL_BASED[0],**hp)
    elif algorithm in CLASSICAL[:3]:
        policy = create_algorithm(algorithm)
    elif algorithm in DQN_ALGORITHMS:
        from .dqn import DQNTrainer, EpsilonPolicy, BATCH
        if algorithm in TEMPORAL:
            from .temporal_dqn import TemporalPolicy, TemporalTrainer, episode_transitions
            policy = TemporalPolicy(caps.keys, 30_000 + repetition, temporal=algorithm == TEMPORAL[0])
            trainer = TemporalTrainer(policy,**hp)
        else:
            policy = create_algorithm("neural-v1", keys=caps.keys, seed=30_000 + repetition, device="cpu")
            trainer = DQNTrainer(policy,**hp)
        if algorithm in ACTIVE:
            from .active_collection import CollectionLedger
            collector = CollectionLedger(caps,guided=algorithm==ACTIVE[0])
            action_rng = random.Random(40_000+repetition)
        replay = []
        replay_bytes = 0
        windows = []
        if algorithm == "dqn-nstep-v1":
            from .long_horizon import episode_windows, prioritized_sample, update_windows
    elif algorithm in ("actor-critic-v1", "ppo-v1"):
        from .actor_critic import ActorCriticTrainer, SamplingActor
        policy = create_algorithm("actor-critic-v1", capabilities=caps, seed=30_000 + repetition, device="cpu")
        if algorithm == "ppo-v1":
            from .ppo import Collector, PPOTrainer
            trainer = PPOTrainer(policy,**hp)
        else:
            trainer = ActorCriticTrainer(policy)
    with TemporaryDirectory(prefix="cv-play-comparison-train-") as root:
        profile = Profile(Path(root))
        profile.bind_environment(name)
        if algorithm == "novelty-v1":
            from .novelty import NoveltyExplorer
            policy = NoveltyExplorer(profile, name, caps)
        for i in range(episodes):
            if algorithm in MODEL_BASED:
                model = policy.episode(rng.randrange(10**9),training=True)
            elif algorithm in RELATIONAL:
                model = RelationalPolicy(values, rng.randrange(10**9), training=True,
                                         source=source_values, source_blocked=source_blocked)
            elif algorithm == "credit-v1":
                model = CreditPolicy(values, rng.randrange(10**9), training=True)
            elif algorithm in ACTIVE:
                model = collector.episode(policy,action_rng.randrange(10**9),max(.05,1-i/max(1,episodes*.7)))
            elif algorithm in TEMPORAL:
                model = policy.episode(rng=rng, epsilon=max(.05, 1 - i / max(1, episodes * .7)))
            elif algorithm in DQN_ALGORITHMS:
                model = EpsilonPolicy(policy, rng, max(.05, 1 - i / max(1, episodes * .7)))
            elif algorithm == "ppo-v1":
                model = Collector(policy, rng)
            elif algorithm == "actor-critic-v1":
                model = SamplingActor(policy, rng)
            else:
                model = policy
            row, batch, audit = _run(factory, goal, profile, seeds[i % len(seeds)], steps,
                              model=model, learn=True, transitions=algorithm in DQN_ALGORITHMS + MODEL_BASED or algorithm == "ppo-v1")
            rows.append(row)
            if algorithm in MODEL_BASED:
                if batch:
                    policy.update(model,batch,step_budget=steps)
                    updates += 1
                else:
                    model.verify(batch,step_budget=steps)
                row["model_based"]=model.metrics
            elif algorithm in RELATIONAL:
                if model.pending is not None or model.native_audit != audit:
                    raise ValueError("Relational feedback differs from recorded evidence")
                source_proposals += model.source_proposals
                updates += int(learn_values(values, model.trials))
            elif algorithm == "credit-v1":
                if [(t.state, t.action, t.reward, t.terminal, t.source) for t in model.trials] != audit:
                    raise ValueError("Credit feedback differs from recorded evidence")
                estimates = returns(model.trials) if model.trials else None
                if estimates is not None:
                    for key, value in estimates:
                        total, count = values.get(key, (0., 0))
                        values[key] = (total + value, count + 1)
                    updates += 1
            elif algorithm in DQN_ALGORITHMS:
                if algorithm in ACTIVE:
                    row["collection"]=collector.commit(model,batch,step_budget=steps)
                    if row["collection"]["actions"]!=row["steps"]:
                        raise ValueError("Collection count differs from recorded episode")
                replay_bytes += sum(len(t.before) + len(t.after) for t in batch)
                if replay_bytes > 32 * 1024 * 1024:
                    raise ValueError("Comparison replay byte budget exceeded")
                if algorithm == "dqn-nstep-v1":
                    if batch:
                        windows.extend(episode_windows(batch, horizon=3))
                    if windows:
                        update_windows(trainer, prioritized_sample(windows, rng, min(BATCH, len(windows))))
                        updates += 1
                else:
                    if algorithm in TEMPORAL:
                        items = episode_transitions(batch) if batch else ()
                        expected = [(tuple(sha256(png).hexdigest() for png in item.before),item.native.action)
                                    for item in items]
                        if model.audit != expected:
                            raise ValueError("Temporal decision history differs from recorded replay")
                        replay.extend(items)
                    else:
                        replay.extend(batch)
                    if replay:
                        trainer.update(rng.sample(replay, min(BATCH, len(replay))))
                        updates += 1
            elif algorithm == "ppo-v1":
                if batch:
                    trainer.update(model,batch,step_budget=steps)
                    updates += 1
                elif model.samples:
                    raise ValueError("Missing PPO recorded trajectory")
            elif algorithm == "actor-critic-v1":
                if (model.pending is not None or
                        [(sha256(t.png).hexdigest(), policy.actions[t.action].key, t.reward,
                          t.terminal, t.source) for t in model.trials] != audit):
                    raise ValueError("Actor feedback differs from recorded evidence")
                # The existing actor contract accepts only complete episodes.
                if row["terminal"] and model.trials:
                    trainer.update([model.trials])
                    updates += 1
        if algorithm in MODEL_BASED:
            raw = policy.snapshot()
            size = len(raw["rows"])
            frozen = ("modelbased", policy)
        elif algorithm in CLASSICAL[:3] or algorithm == "novelty-v1":
            raw = [s.to_dict() for s in profile.candidates()]
            size = len(raw)
            frozen = ("skills", raw)
        elif algorithm in RELATIONAL:
            raw = snapshot(values)
            size = len(raw)
            frozen = ("relational", raw)
        elif algorithm == "credit-v1":
            raw = [[state, action, total, count] for (state, action), (total, count)
                   in sorted(values.items())]
            size = len(raw)
            frozen = ("credit", raw)
        else:
            raw = policy.export_state()
            size = sum(len(v) for v in raw.values())
            frozen = ("temporal" if algorithm in TEMPORAL else "neural", policy)
    return frozen, dict(status="trained", policy_sha256=_digest(raw), policy_size=size,
                        updates=updates, training=rows,
                        **({"novelty": policy.diagnostics()} if algorithm == "novelty-v1" else {}),
                        **({"sequence_replay": dict(horizon=3, alpha=.6, beta=.4, windows=len(windows),
                           multi_step=sum(len(w.transitions) > 1 for w in windows),
                           terminal_windows=sum(w.last.terminal for w in windows))}
                           if algorithm == "dqn-nstep-v1" else {}),
                        **({"temporal": dict(stack=3, distinct_history=algorithm == TEMPORAL[0],
                                            replay_items=len(replay))} if algorithm in TEMPORAL else {}),
                        **({"ppo": trainer.diagnostics()} if algorithm == "ppo-v1" else {}),
                        **({"collection": collector.diagnostics()} if algorithm in ACTIVE else {}),
                        **({"model_based": policy.diagnostics()} if algorithm in MODEL_BASED else {}),
                        **({"relational": dict(source=source_report, source_proposals=source_proposals,
                                               source_authority="candidate-only",
                                               blocked_source_actions=len(source_blocked))}
                           if algorithm in RELATIONAL else {}))


def _arguments(frozen, seed, caps):
    kind, raw = frozen
    if kind == "skills":
        skills = [Skill.parse(s) for s in raw]
        for skill in skills:
            caps.authorize(skill.action)
        return dict(skills=skills)
    if kind == "credit":
        return dict(model=CreditPolicy({(s, a): (t, n) for s, a, t, n in raw}, seed))
    if kind == "relational":
        from .relational_learning import RelationalPolicy, restore_values
        return dict(model=RelationalPolicy(restore_values(raw), seed))
    if kind == "modelbased":
        if caps != raw.caps:
            raise ValueError("Frozen model-based scope differs")
        return dict(model=raw.episode(seed))
    if kind == "temporal":
        if caps.extended or caps.keys != raw.keys:
            raise ValueError("Frozen temporal policy scope differs")
        return dict(model=raw.episode())
    if kind == "neural":
        return dict(model=raw)
    raise ValueError("Unknown frozen comparison policy")


def _evaluate(name, frozen, spec, repetition, split, *, registry=None):
    factory, goal = (GAMES if registry is None else registry)[name]
    caps = capabilities_for(factory)
    initial_digest = (_digest(frozen[1].snapshot()) if frozen[0] == "modelbased" else
                      _digest(frozen[1].export_state()) if frozen[0] in ("neural", "temporal") else None)
    rows = {arm: [] for arm in ("empty", "candidate", "random")}
    with TemporaryDirectory(prefix="cv-play-comparison-eval-") as root:
        profile = Profile(Path(root))
        for index, seed in enumerate(_seeds(spec, split, repetition)):
            arms = tuple(rows)
            shift = index % len(arms)
            for arm in arms[shift:] + arms[:shift]:
                args = (_arguments(frozen, seed, caps) if arm == "candidate" else
                        dict(model=RandomBaseline(seed)) if arm == "random" else {})
                modelbased = arm == "candidate" and frozen[0] == "modelbased"
                row, batch, _ = _run(factory, goal, profile, seed, spec["steps"], transitions=modelbased, **args)
                if modelbased:
                    args["model"].verify(batch,step_budget=spec["steps"])
                    row["model_based"]=args["model"].metrics
                rows[arm].append(row)
            if len({values[-1]["initial_frame"] for values in rows.values()}) != 1:
                raise ValueError("Comparison initial observations differ")
    if frozen[0] in ("neural", "temporal") and initial_digest != _digest(frozen[1].export_state()):
        raise ValueError("Frozen neural policy changed during evaluation")
    if frozen[0] == "modelbased" and initial_digest != _digest(frozen[1].snapshot()):
        raise ValueError("Frozen model-based policy changed during evaluation")
    summary = {}
    for arm, values in rows.items():
        n = len(values)
        native = [r for r in values if r["reward"] is not None]
        summary[arm] = dict(
            episodes=n, native_reward_episodes=len(native),
            terminal_rate=sum(r["terminal"] for r in values) / n,
            positive_terminal_rate=sum(r["terminal"] and r["reward"] is not None
                                       and r["reward"] > 0 for r in values) / n,
            mean_reward=sum(r["reward"] for r in native) / len(native) if native else None,
            mean_steps=sum(r["steps"] for r in values) / n,
            abstention_rate=sum(r["abstained"] for r in values) / n,
            mean_unique_frames=sum(r["unique_frames"] for r in values) / n,
            mean_unique_actions=sum(r["unique_actions"] for r in values) / n,
            mean_unique_state_actions=sum(r["unique_state_actions"] for r in values) / n)
    return dict(split=split, results=rows, summary=summary)


def _frames(report):
    return {r["initial_frame"] for rows in report["results"].values() for r in rows}


def _rank(repetitions):
    # Qualification gate first; then positive terminal rate, then native
    # returns. Abstentions with unknown total get no reward advantage.
    summaries = [r["development"]["summary"]["candidate"] for r in repetitions]
    return (sum(r["development_pass"] for r in repetitions),
            sum(s["positive_terminal_rate"] for s in summaries),
            sum(s["mean_reward"] if s["mean_reward"] is not None else -1e6 for s in summaries))


def _training_frames(run):
    frames = {row["initial_frame"] for row in run["training"]}
    source = run.get("relational", {}).get("source")
    if source is not None:
        frames.update(row["initial_frame"] for row in source["training"])
    return frames


def _build(spec):
    records, selected_policies = {}, {}
    for name in spec["games"]:
        candidates, policies = {}, {}
        for algorithm in spec["algorithms"]:
            reports, frozen_runs = [], []
            for repetition in range(spec["repetitions"]):
                frozen, row = _fit(name, algorithm, spec, repetition)
                if frozen is None:
                    reports.append(row)
                    continue
                dev = _evaluate(name, frozen, spec, repetition, "development")
                overlap = len(_training_frames(row) & _frames(dev))
                reports.append(dict(row, development=dev, train_development_overlap=overlap,
                                    development_pass=overlap == 0 and _pass(dev)))
                frozen_runs.append(frozen)
            candidates[algorithm] = reports
            if len(frozen_runs) == spec["repetitions"]:
                policies[algorithm] = frozen_runs
        # A development frame shared with any inspected training run is not
        # independent, even when the matching seed belongs to another repeat.
        training_frames = {frame for runs in candidates.values()
                           for run in runs if run["status"] == "trained" for frame in _training_frames(run)}
        for runs in candidates.values():
            for run in runs:
                if run["status"] == "trained":
                    overlap = len(training_frames & _frames(run["development"]))
                    run["train_development_overlap"] = overlap
                    run["development_pass"] = overlap == 0 and _pass(run["development"])
        # Compare algorithms only within the same game and budget. Stable
        # order breaks ties; no holdout is touched by this decision.
        selected = max(policies, key=lambda a: _rank(candidates[a])) if policies else None
        records[name] = dict(algorithms=candidates, selected=selected)
        selected_policies[name] = policies.get(selected, [])
    return records, selected_policies


def train_comparison(root, *, games=tuple(GAMES), algorithms=CLASSICAL,
                     episodes=4, steps=24, repetitions=3):
    spec = scope(games, algorithms, episodes, steps, repetitions)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    games_report, _ = _build(spec)
    payload = dict(scope=spec, games=games_report, holdout_evaluated=False, promotion=False)
    ident = ReasoningArtifacts(root).save(KIND, payload)
    return dict(artifact=ident, **payload)


def evaluate_comparison(root, ident):
    payload = ReasoningArtifacts(root).load(KIND, ident)
    if set(payload) != {"scope", "games", "holdout_evaluated", "promotion"} or not isinstance(payload["scope"], dict):
        raise ValueError("Comparison scope differs")
    spec = payload["scope"]
    required = {"games", "algorithms", "episodes", "steps", "repetitions"}
    if not required <= set(spec):
        raise ValueError("Comparison scope differs")
    if (set(payload) != {"scope", "games", "holdout_evaluated", "promotion"}
            or spec != scope(spec["games"], spec["algorithms"], spec["episodes"],
                             spec["steps"], spec["repetitions"])
            or payload["holdout_evaluated"] is not False or payload["promotion"] is not False):
        raise ValueError("Comparison scope differs")
    records, policies = _build(spec)
    if records != payload["games"]:
        raise ValueError("Comparison training or development evidence differs")
    # Verify ALL games before accessing ANY holdout seed.
    output = {}
    for name, record in records.items():
        selected = record["selected"]
        reports = []
        if selected is not None:
            # Account for initial frames inspected by every candidate/run,
            # not just the selected learner.
            seen = set()
            for runs in record["algorithms"].values():
                for run in runs:
                    if run["status"] == "trained":
                        seen.update(_training_frames(run))
                        seen.update(_frames(run["development"]))
            for repetition, frozen in enumerate(policies[name]):
                dev = record["algorithms"][selected][repetition]
                holdout = _evaluate(name, frozen, spec, repetition, "holdout")
                overlap = len(seen & _frames(holdout))
                reports.append(dict(holdout=holdout, holdout_initial_frame_overlap=overlap,
                                    development_pass=dev["development_pass"],
                                    qualified=dev["development_pass"] and overlap == 0 and _pass(holdout)))
        output[name] = dict(selected=selected, repetitions=reports,
                            qualified=bool(reports) and all(r["qualified"] for r in reports))
    return dict(artifact=ident, games=output, total_games=len(output),
                qualified_games=sum(r["qualified"] for r in output.values()),
                holdout_evaluated=True, promotion=False, public_reference=True,
                cross_game_reward_aggregation=False)
