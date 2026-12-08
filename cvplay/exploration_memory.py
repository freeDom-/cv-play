"""Versioned, bounded exploration memory committed with native evidence."""
from contextlib import closing
from dataclasses import dataclass
import json
import math

from .actions import ActionCapabilities, ExtendedAction, action_dict
from .core import Action
from .demo import PROBES
from .discovery import AdaptiveActionModel, RelativeActionModel, MAX_STATES, MAX_PROPOSALS, MAX_REGIONS
from .relative import RelativeSkill
from .storage import canonical


def _rgb(value, maximum):
    if (not isinstance(value, list) or len(value) != 3 or
            any(type(v) is not int or not 0 <= v <= maximum for v in value)):
        raise ValueError("Invalid stored exploration color")
    return tuple(value)


def _state(raw, domain):
    if domain == "relative":
        if not isinstance(raw, list) or len(raw) > 256:
            raise ValueError("Invalid relative context")
        colors = tuple(_rgb(v, 7) for v in raw)
        if colors != tuple(sorted(colors)):
            raise ValueError("Invalid relative context ordering")
        return colors
    if (domain != "absolute" or not isinstance(raw, list) or len(raw) != 2 or
            not isinstance(raw[0], list) or len(raw[0]) != len(PROBES) or
            not isinstance(raw[1], list) or len(raw[1]) > MAX_REGIONS):
        raise ValueError("Invalid absolute state")
    probes = tuple(_rgb(v, 255) for v in raw[0])
    regions = []
    for pair in raw[1]:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Invalid stored region")
        point, color = pair
        if (not isinstance(point, list) or len(point) != 2 or
                any(type(v) not in (int, float) or not 0 <= v <= 1 for v in point)):
            raise ValueError("Invalid stored region point")
        regions.append((tuple(point), _rgb(color, 255)))
    return probes, tuple(regions)


def _proposal(raw, domain, caps):
    if domain == "relative":
        skill = RelativeSkill.parse(raw)
        caps.authorize(skill.action)
        return skill
    action = (Action(raw["key"]) if isinstance(raw, dict) and set(raw) == {"kind", "key"}
              and raw["kind"] == "tap" else ExtendedAction.parse(raw))
    caps.authorize(action)
    return action


@dataclass(frozen=True)
class MemoryUpdate:
    policy: str
    scope: str
    rows: tuple

    def write(self, db):
        """Use the caller's evidence transaction; no separate crash window."""
        for domain, state, proposal, reward in self.rows:
            params = (self.policy, self.scope, domain, state)
            known_state = db.execute(
                "SELECT 1 FROM explorer_trials WHERE policy=? AND scope=? AND domain=? AND state=? LIMIT 1",
                params).fetchone()
            if not known_state:
                count = db.execute(
                    "SELECT COUNT(DISTINCT state) FROM explorer_trials WHERE policy=? AND scope=? AND domain=?",
                    params[:3]).fetchone()[0]
                if count >= MAX_STATES:
                    raise RuntimeError("Persistent explorer state budget changed")
            count = db.execute(
                "SELECT COUNT(*) FROM explorer_trials WHERE policy=? AND scope=? AND domain=? AND state=?",
                params).fetchone()[0]
            if count >= MAX_PROPOSALS and not db.execute(
                    "SELECT 1 FROM explorer_trials WHERE policy=? AND scope=? AND domain=? AND state=? AND proposal=?",
                    (*params, proposal)).fetchone():
                raise RuntimeError("Persistent explorer proposal budget changed")
            db.execute("""INSERT INTO explorer_trials(policy,scope,domain,state,proposal,reward)
                          VALUES (?,?,?,?,?,?)
                          ON CONFLICT(policy,scope,domain,state,proposal)
                          DO UPDATE SET reward=excluded.reward""", (*params, proposal, reward))


class PersistentExplorer:
    """Opt-in offline wrapper; no pickles, model secrets or executable state."""
    def __init__(self, profile, environment, policy, capabilities):
        if policy not in ("adaptive", "relative") or not isinstance(capabilities, ActionCapabilities):
            raise ValueError("Invalid persistent explorer configuration")
        profile.check_environment(environment)
        self.environment = environment
        self.profile = profile
        self.policy = policy + "-v1"
        self.capabilities = capabilities
        self.scope = canonical(dict(environment=environment, capabilities=capabilities.describe()))
        from .algorithms import create_algorithm
        self.model = create_algorithm(self.policy)
        with closing(profile.connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS explorer_trials (
                       id INTEGER PRIMARY KEY, policy TEXT NOT NULL, scope TEXT NOT NULL,
                       domain TEXT NOT NULL, state TEXT NOT NULL, proposal TEXT NOT NULL,
                       reward REAL, UNIQUE(policy,scope,domain,state,proposal))""")
            rows = db.execute("""SELECT domain,CASE WHEN length(state)<=8192 THEN state END,
                       CASE WHEN length(proposal)<=4096 THEN proposal END,reward FROM explorer_trials
                       WHERE policy=? AND scope=? ORDER BY id LIMIT ?""",
                       (self.policy, self.scope, 2*MAX_STATES*MAX_PROPOSALS+1)).fetchall()
        if len(rows) > 2*MAX_STATES*MAX_PROPOSALS:
            raise ValueError("Stored exploration memory exceeds limits")
        for domain, raw_state, raw_proposal, reward in rows:
            if domain not in ("absolute", "relative") or (domain == "relative" and policy != "relative"):
                raise ValueError("Invalid exploration memory domain")
            if reward is not None and (type(reward) not in (int, float) or not math.isfinite(reward)):
                raise ValueError("Invalid stored exploration reward")
            if raw_state is None or raw_proposal is None:
                raise ValueError("Stored exploration record exceeds size limits")
            state = _state(json.loads(raw_state), domain)
            proposal = _proposal(json.loads(raw_proposal), domain, capabilities)
            target = self.model.attempts if domain == "absolute" else self.model.relative_attempts
            if state not in target and len(target) >= MAX_STATES:
                raise ValueError("Stored exploration state budget exceeded")
            outcomes = target.setdefault(state, {})
            if proposal in outcomes or len(outcomes) >= MAX_PROPOSALS:
                raise ValueError("Invalid or excessive stored proposals")
            outcomes[proposal] = reward
        profile.bind_environment(environment)

    def check_profile(self, profile, capabilities):
        if profile.root.resolve() != self.profile.root.resolve():
            raise ValueError("Persistent explorer belongs to a different profile")
        profile.check_environment(self.environment)
        if capabilities != self.capabilities:
            raise ValueError("Persistent explorer capability scope changed")

    def decide(self, obs, allowed_keys, history, goal):
        return self.decide_action(obs, ActionCapabilities(tuple(allowed_keys)), history, goal)

    def decide_action(self, obs, capabilities, history, goal):
        if capabilities != self.capabilities:
            raise ValueError("Persistent explorer capability scope changed")
        return self.model.decide_action(obs, capabilities, history, goal)

    def memory_update(self, obs, action, outcome, reward_source):
        self.capabilities.authorize(action)
        reward = outcome.reward if reward_source == "native" else None
        rows = []
        signature = self.model._signature(obs)
        absolute = self.model.attempts.get(signature)
        if absolute is not None and (action in absolute or len(absolute) < MAX_PROPOSALS):
            rows.append(("absolute", canonical(signature), canonical(action_dict(action)), reward))
        if isinstance(self.model, RelativeActionModel):
            visible = self.model._visible(obs)
            context = self.model._context(visible)
            relative = self.model.relative_attempts.get(context)
            skill = RelativeSkill.from_action(obs, action, visible=visible)
            if relative is not None and skill is not None and (skill in relative or len(relative) < MAX_PROPOSALS):
                rows.append(("relative", canonical(context), canonical(skill.to_dict()), reward))
        return MemoryUpdate(self.policy, self.scope, tuple(rows))

    def observe_outcome(self, obs, action, outcome, reward_source):
        # The engine commits memory_update with evidence before this in-memory hook.
        self.model.observe_outcome(obs, action, outcome, reward_source)

    observe_action_outcome = observe_outcome
