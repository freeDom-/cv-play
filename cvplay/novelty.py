"""Bounded offline novelty exploration; visitation is never a reward."""
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
import re

from .actions import ActionCapabilities, action_dict
from .core import Action, Decision, ExtendedSkill, Skill
from .demo import PROBES
from .discovery import MAX_STATES, MAX_PROPOSALS, proposals
from .exploration_memory import PersistentExplorer, _proposal
from .storage import canonical

GRID = tuple(((x + .5) / 8, (y + .5) / 6) for y in range(6) for x in range(8))
MAX_VISITS = 65535


def fingerprint(obs):
    """Quantized spatial samples, deliberately approximate, not semantic identity."""
    return sha256(bytes(c // 32 for pixel in obs.pixels(GRID) for c in pixel)).hexdigest()


@dataclass(frozen=True)
class VisitUpdate:
    scope: str
    state: str
    proposal: str
    previous: tuple
    positive: int

    def write(self, db):
        args = (self.scope, self.state, self.proposal)
        old = db.execute("SELECT visits, positives FROM novelty_visits WHERE scope=? AND state=? AND proposal=?", args).fetchone()
        if (tuple(old) if old else (0, 0)) != self.previous:
            raise RuntimeError("Novelty memory changed; reopen profile")
        if old is None:
            states = db.execute("SELECT COUNT(DISTINCT state) FROM novelty_visits WHERE scope=?", (self.scope,)).fetchone()[0]
            count = db.execute("SELECT COUNT(*) FROM novelty_visits WHERE scope=? AND state=?", args[:2]).fetchone()[0]
            if count >= MAX_PROPOSALS or (count == 0 and states >= MAX_STATES):
                raise RuntimeError("Novelty memory budget changed")
        visits, positives = self.previous
        if self.positive not in (0, 1) or visits >= MAX_VISITS:
            raise RuntimeError("Novelty visit budget exhausted")
        db.execute("""INSERT INTO novelty_visits VALUES (?,?,?,?,?)
            ON CONFLICT(scope,state,proposal) DO UPDATE SET
            visits=excluded.visits, positives=excluded.positives""",
            (*args, visits + 1, positives + self.positive))


class NoveltyExplorer(PersistentExplorer):
    """Scoped offline explorer with committed state/action visitation counts.

    Reopen after an interrupted/concurrent write. Coarse state aliases affect
    exploration only; candidates use actual visual predicates and native evidence.
    """
    def __init__(self, profile, environment, capabilities):
        if not isinstance(capabilities, ActionCapabilities):
            raise ValueError("Invalid novelty scope")
        profile.check_environment(environment)
        self.profile, self.environment, self.capabilities = profile, environment, capabilities
        self.scope = canonical(dict(version=1, environment=environment,
                                    capabilities=capabilities.describe()))
        self.visits = {}
        self.global_visits = Counter()
        with closing(profile.connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS novelty_visits (
                scope TEXT NOT NULL,state TEXT NOT NULL,proposal TEXT NOT NULL,
                visits INTEGER NOT NULL,positives INTEGER NOT NULL,
                PRIMARY KEY(scope,state,proposal))""")
            rows = db.execute("""SELECT CASE WHEN length(state)=64 THEN state END,CASE WHEN length(proposal)<=4096 THEN proposal END,
                visits,positives FROM novelty_visits WHERE scope=? ORDER BY state,proposal LIMIT ?""",
                (self.scope, MAX_STATES * MAX_PROPOSALS + 1)).fetchall()
        if len(rows) > MAX_STATES * MAX_PROPOSALS:
            raise ValueError("Novelty memory exceeds budget")
        for state, raw, count, positive in rows:
            if (not isinstance(state, str) or not re.fullmatch(r"[a-f0-9]{64}", state)
                    or raw is None or type(count) is not int or type(positive) is not int
                    or not 1 <= count <= MAX_VISITS or not 0 <= positive <= count):
                raise ValueError("Invalid novelty memory")
            action = _proposal(json.loads(raw), "absolute", capabilities)
            if canonical(action_dict(action)) != raw:
                raise ValueError("Noncanonical novelty action")
            bucket = self.visits.setdefault(state, {})
            if len(self.visits) > MAX_STATES or len(bucket) >= MAX_PROPOSALS:
                raise ValueError("Novelty memory exceeds budget")
            bucket[action] = (count, positive)
            self.global_visits[action] += count
        profile.bind_environment(environment)

    def decide(self, obs, allowed_keys, history, goal):
        return self.decide_action(obs, ActionCapabilities(tuple(allowed_keys)), history, goal)

    def decide_action(self, obs, capabilities, history, goal):
        if capabilities != self.capabilities:
            raise ValueError("Novelty capability scope changed")
        state = fingerprint(obs)
        bucket = self.visits.get(state, {})
        if state not in self.visits and len(self.visits) >= MAX_STATES:
            return Decision(None, "Novelty state budget exhausted")
        recent = Counter(row.get("key") for row in history[-8:]
                         if row.get("before") == obs.digest)
        # Alternate one exploitation opportunity with two exploration opportunities.
        # Never favor a repeatedly ineffective action solely because it once paid off.
        exploit = sum(c for c, _ in bucket.values()) % 3 == 2
        best = None
        rank = None
        for action in proposals(obs, capabilities):
            count, positive = bucket.get(action, (0, 0))
            if count >= MAX_VISITS or (not count and len(bucket) >= MAX_PROPOSALS):
                continue
            rate = positive / count if count else 0.
            score = (exploit and rate >= .5 and recent[action.key] < 2,
                     count == 0, -count, -recent[action.key], rate, -self.global_visits[action])
            if rank is None or score > rank:
                best, rank = action, score
        if best is None:
            return Decision(None, "Novelty action budget exhausted")
        # Never use the approximate state fingerprint as a skill predicate.
        # The engine validates all predicates and qualifies only native evidence.
        cls = Skill if isinstance(best, Action) else ExtendedSkill
        parts = tuple(cls(x, y, rgb, 0, best)
                      for (x, y), rgb in zip(PROBES, obs.pixels(PROBES)))
        first = parts[0]
        skill = cls(first.x, first.y, first.rgb, 0, best, parts[1:])
        return Decision(best, "Replay promising authorized action" if rank[0] else
                        "Explore least visited authorized state/action", skill)

    def memory_update(self, obs, action, outcome, reward_source):
        self.capabilities.authorize(action)
        state = fingerprint(obs)
        previous = self.visits.get(state, {}).get(action, (0, 0))
        positive = int(reward_source == "native" and outcome.reward is not None and outcome.reward > 0)
        return VisitUpdate(self.scope, state, canonical(action_dict(action)), previous, positive)

    def observe_outcome(self, obs, action, outcome, reward_source):
        update = self.memory_update(obs, action, outcome, reward_source)
        count, positive = update.previous
        self.visits.setdefault(update.state, {})[action] = (count + 1, positive + update.positive)
        self.global_visits[action] += 1

    observe_action_outcome = observe_outcome

    def diagnostics(self):
        return dict(states=len(self.visits),
                    state_actions=sum(map(len, self.visits.values())),
                    visits=sum(self.global_visits.values()),
                    repeated_visits=sum(c - 1 for b in self.visits.values() for c, _ in b.values()))
