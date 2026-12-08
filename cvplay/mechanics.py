"""Bounded discovery of multi-action hypotheses on resettable reference games."""
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from itertools import product
import json
import re
import time
import uuid

from .actions import capabilities_for, action_dict
from .benchmark_games import SPLIT_SEEDS
from .core import Decision
from .credit import action_pool
from .engine import EVALUATION_SEEDS, run_episode
from .storage import canonical

MAX_CANDIDATES = 16
MAX_CATALOG = 8
MAX_REPORTS = 100
IDENT = re.compile(r"[a-z][a-z0-9_-]{0,63}")
REPORT_ID = re.compile(r"[0-9a-f]{32}")


def parse_sequences(raw, catalog_size, length, limit):
    if (type(catalog_size) is not int or not 1 <= catalog_size <= MAX_CATALOG or
            type(length) is not int or not 2 <= length <= 3 or
            type(limit) is not int or not 1 <= limit <= MAX_CANDIDATES):
        raise ValueError("Invalid mechanics sequence limits")
    if not isinstance(raw, dict) or set(raw) != {"sequences"}:
        raise ValueError("Invalid hypothesis response")
    sequences = raw["sequences"]
    if not isinstance(sequences, list) or not 1 <= len(sequences) <= limit:
        raise ValueError("Invalid hypothesis count")
    result = []
    for sequence in sequences:
        if (not isinstance(sequence, list) or len(sequence) != length or
                any(type(index) is not int or not 0 <= index < catalog_size for index in sequence)):
            raise ValueError("Invalid hypothesis action reference")
        item = tuple(sequence)
        if item in result:
            raise ValueError("Duplicate hypothesis sequence")
        result.append(item)
    return tuple(result)


class SequencePolicy:
    def __init__(self, actions):
        self.actions = iter(actions)

    def decide(self, obs, allowed_keys, history, goal):
        return Decision(next(self.actions, None), "Test bounded action sequence")

    def decide_action(self, obs, caps, history, goal):
        action = next(self.actions, None)
        if action is not None:
            caps.authorize(action)
        return Decision(action, "Test bounded action sequence")


def _reset(factory, seed, caps):
    env = factory()
    try:
        env.reset(seed)
        if capabilities_for(env) != caps:
            raise ValueError("Experiment action scope changed")
        return env
    except BaseException:
        env.close()
        raise


def _run(factory, profile, seed, caps, actions):
    for action in actions:
        caps.authorize(action)
    env = _reset(factory, seed, caps)
    result = run_episode(env, profile, SequencePolicy(actions), "Test sequence hypothesis",
                         max_steps=len(actions), mode="mechanics-experiment",
                         expected_capabilities=caps)
    row = asdict(result)
    row["requested_steps"] = len(actions)
    return row


def _verdict(candidate, controls):
    rows = [candidate, *controls]
    if len({r["initial_frame"] for r in rows}) != 1:
        raise ValueError("Paired experiment initial observations differ")
    if any(r["unknown_rewards"] or r["reward"] is None or
           (r["steps"] != r["requested_steps"] and not r["terminal"]) for r in rows):
        return "inconclusive"
    if (candidate["steps"] == candidate["requested_steps"] and candidate["terminal"]
            and candidate["reward"] > 0 and
            all(candidate["reward"] > row["reward"] for row in controls)):
        return "supported"
    return "contradicted"


class MechanicsStore:
    """Immutable experiment reports; no promotion or native evidence changes."""
    def __init__(self, profile):
        self.profile = profile
        with closing(profile.connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS mechanics_reports (
                id TEXT PRIMARY KEY, created REAL NOT NULL, report TEXT NOT NULL)""")

    def list(self):
        with closing(self.profile.connect()) as db:
            rows = db.execute("SELECT report FROM mechanics_reports ORDER BY created DESC,id LIMIT ?",
                              (MAX_REPORTS,)).fetchall()
        return [json.loads(row[0]) for row in rows]

    def get(self, ident):
        if not isinstance(ident, str) or not REPORT_ID.fullmatch(ident):
            raise ValueError("Invalid mechanics report ID")
        with closing(self.profile.connect()) as db:
            row = db.execute("SELECT report FROM mechanics_reports WHERE id=?", (ident,)).fetchone()
        if row is None:
            raise ValueError("Unknown mechanics report")
        return json.loads(row[0])

    def discover(self, game, factory, goal, *, length=2, limit=8, trials=2, model=None, refine=None):
        if (not isinstance(game, str) or not IDENT.fullmatch(game) or
                type(length) is not int or not 2 <= length <= 3 or
                type(limit) is not int or not 1 <= limit <= MAX_CANDIDATES or
                type(trials) is not int or not 2 <= trials <= 4 or
                not isinstance(goal, str) or not 1 <= len(goal.strip()) <= 1000):
            raise ValueError("Invalid mechanics discovery settings")
        if refine is not None and model is not None:
            raise ValueError("Refinement uses offline bounded search")
        self.profile.check_environment(game)
        caps = capabilities_for(factory)
        excluded = set(self.profile.evaluation_seeds(EVALUATION_SEEDS))
        seeds = [s for s in SPLIT_SEEDS["train"] if s not in excluded][:trials]
        if len(seeds) != trials:
            raise ValueError("Insufficient non-evaluation experiment seeds")
        with closing(self.profile.connect()) as db:
            if db.execute("SELECT COUNT(*) FROM mechanics_reports").fetchone()[0] >= MAX_REPORTS:
                raise ValueError("Mechanics report budget exhausted")
        env = _reset(factory, seeds[0], caps)
        try:
            obs = env.observe()
        finally:
            env.close()
        catalog = action_pool(obs, caps)[:MAX_CATALOG]
        if not catalog:
            raise ValueError("No authorized experiment actions")
        for action in catalog:
            caps.authorize(action)
        tested = set()
        if refine is not None:
            previous = self.get(refine)
            if (previous["game"] != game or previous["capabilities"] != caps.describe() or
                    previous["catalog"] != [action_dict(a) for a in catalog] or
                    previous["catalog_frame"] != obs.digest or previous["seeds"] != seeds or
                    previous.get("length") != length):
                raise ValueError("Refinement scope changed")
            for seq in previous["tested_sequences"]:
                checked, = parse_sequences({"sequences":[seq]},len(catalog),length,1)
                tested.add(checked)
        if model is not None:
            raw = model.propose_sequences(obs, caps, catalog, goal, length=length, limit=limit)
        else:
            # At most 8**3 sequences. Grow coverage across catalog indices
            # and never revisit a sequence in this refinement lineage.
            search = sorted(product(range(len(catalog)), repeat=length),
                            key=lambda seq: (max(seq), sum(seq), seq))
            remaining = [seq for seq in search if seq not in tested][:limit]
            if not remaining:
                raise ValueError("All sequences in this scope have been tested")
            raw = {"sequences": [list(seq) for seq in remaining]}
        sequences = parse_sequences(raw, len(catalog), length, limit)
        self.profile.bind_environment(game)
        hypotheses = []
        for sequence in sequences:
            actions = tuple(catalog[i] for i in sequence)
            ablations = tuple(dict.fromkeys(actions[:i]+actions[i+1:] for i in range(length)))
            observations = []
            arms = (actions, *ablations)
            for index,seed in enumerate(seeds):
                order = list(range(len(arms)))
                shift = index % len(arms)
                order = order[shift:]+order[:shift]
                results = {i:_run(factory,self.profile,seed,caps,arms[i]) for i in order}
                candidate = results[0]
                controls = [results[i] for i in range(1,len(arms))]
                observations.append(dict(seed=seed,candidate=candidate,controls=controls,
                                         execution_order=order,verdict=_verdict(candidate,controls)))
            counts = dict(Counter(row["verdict"] for row in observations))
            if counts.get("supported",0) == trials:
                status = "supported"
            elif counts.get("supported",0) and counts.get("contradicted",0):
                status = "mixed"
            elif counts.get("contradicted",0) == trials:
                status = "contradicted"
            else:
                status = "inconclusive"
            hypotheses.append(dict(sequence=list(sequence), statement="Full sequence reaches positive terminal native reward and outperforms each one-action ablation",
                                   status=status,counts=counts,observations=observations,
                                   controls=[[action_dict(a) for a in control] for control in ablations]))
        ident = uuid.uuid4().hex
        report = dict(id=ident,schema_version=1,game=game,capabilities=caps.describe(),
                      proposal_source="multimodal" if model is not None else "bounded_search",
                      catalog=[action_dict(action) for action in catalog],catalog_frame=obs.digest,
                      seeds=seeds,length=length,parent=refine,
                      tested_sequences=[list(seq) for seq in sorted(tested | set(sequences))],
                      hypotheses=hypotheses,promotion=False,
                      reward_source="native",scope="resettable reference environment")
        with closing(self.profile.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT COUNT(*) FROM mechanics_reports").fetchone()[0] >= MAX_REPORTS:
                raise ValueError("Mechanics report budget exhausted")
            db.execute("INSERT INTO mechanics_reports VALUES (?,?,?)",(ident,time.time(),canonical(report)))
        return report
