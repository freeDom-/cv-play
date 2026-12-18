"""One-step guarded navigation proposals and an offline recording replay."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from .actions import ExtendedAction
from .core import Action
from .discovery_evidence import _capabilities
from .discovery_graph import MAX_HOPS, MIN_SUPPORT, STATE, suggest_route
from .discovery_states import VERSION, _connect, _contexts, _evidence, _hash


def _action(value):
    if type(value) is dict and value.get("kind") == "tap":
        if set(value) != {"kind", "key"}:
            raise ValueError("Invalid tap proposal")
        return Action(value["key"])
    return ExtendedAction.parse(value)


class RouteGuard:
    """Compare exact contextual observations and confirmed deliveries.

    A sequence is assigned by the caller's observation source and must be
    strictly increasing across before/after checks. The caller still owns
    freshness, scope identity, permission and dispatch through its broker.
    This class neither captures nor sends input.
    """

    def __init__(self, candidate, capabilities):
        steps = candidate.get("steps") if type(candidate) is dict else None
        if not (type(steps) is list and 1 <= len(steps) <= MAX_HOPS and
                candidate.get("status") == "candidate" and
                candidate.get("authority") == "descriptive_only"):
            raise ValueError("Expected bounded descriptive route")
        path = []
        last = None
        for step in steps:
            if type(step) is not dict:
                raise ValueError("Invalid route step")
            source, target = step.get("before"), step.get("expected_after")
            support = step.get("sessions")
            if (any(type(x) is not str or not STATE.fullmatch(x) for x in (source, target)) or
                    source[:64] == target[:64] or (last is not None and last != source) or
                    type(support) is not list or not MIN_SUPPORT <= len(support) <= 16 or
                    any(type(x) is not str for x in support) or len(set(support)) != len(support)):
                raise ValueError("Discontinuous or unsupported route")
            action = _action(step.get("action"))
            capabilities.authorize(action)
            path.append((source, action, target))
            last = target
        self._path = tuple(path)
        self._phase = "ready"
        self._verified = 0
        self._last_sequence = -1
        self._reason = None

    @property
    def report(self):
        return dict(status=self._phase, reason=self._reason, verified=self._verified,
                    planned=len(self._path), authority="descriptive_only")

    def _stop(self, reason):
        if self._phase not in ("abstained", "complete"):
            self._phase, self._reason = "abstained", reason

    def _fresh(self, sequence):
        if type(sequence) is not int or sequence <= self._last_sequence:
            self._stop("stale_observation")
            return False
        self._last_sequence = sequence
        return True

    def propose(self, state, sequence):
        """Return at most one action proposal for a fresh exact before state."""
        if self._phase in ("complete", "abstained"):
            return None
        if self._phase != "ready":
            self._stop("unfinished_step")
            return None
        if not self._fresh(sequence):
            return None
        source, action, _ = self._path[self._verified]
        if state != source:
            self._stop("unexpected_before")
            return None
        self._phase = "awaiting_delivery"
        return action

    def acknowledge(self, action, *, delivered):
        """The isolated caller reports the exact observed broker result."""
        if self._phase in ("complete", "abstained"):
            return
        if self._phase != "awaiting_delivery":
            self._stop("unexpected_delivery")
        elif delivered is not True:
            self._stop("delivery_not_confirmed")
        elif action != self._path[self._verified][1]:
            self._stop("unexpected_action")
        else:
            self._phase = "awaiting_observation"

    def verify(self, state, sequence):
        """Record one verified transition; issue no proposal from this frame."""
        if self._phase in ("complete", "abstained"):
            return False
        if self._phase != "awaiting_observation":
            self._stop("delivery_not_confirmed")
            return False
        if not self._fresh(sequence):
            return False
        if state != self._path[self._verified][2]:
            self._stop("unexpected_after")
            return False
        self._verified += 1
        self._phase = "complete" if self._verified == len(self._path) else "ready"
        return True


def replay_route(root, training, trial, goal, *, max_hops=6):
    """Evaluate the guard against a held-out indexed recording. No input."""
    if trial in training:
        raise ValueError("Trial must be separate from route evidence")
    with closing(_connect(Path(root).resolve())) as db:
        raw = _evidence(db, trial)
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='discovery_state_session_v1'").fetchone():
            raise ValueError("Index discovery states before replay")
        receipt = db.execute("SELECT evidence FROM discovery_state_session_v1 WHERE session=?", (trial,)).fetchone()
        if receipt != (sha256(raw.encode()).hexdigest(),):
            raise ValueError("Trial not indexed on its current evidence")
    body = json.loads(raw)
    start = ":".join(next(_contexts(body)))
    candidate = suggest_route(root, training, start, goal, max_hops=max_hops)
    return _replay_candidate(candidate, body, trial, start)


def _replay_candidate(candidate, body, trial, start):
    """Replay only the caller's already-derived scoped route."""
    states = iter(":".join(item) for item in _contexts(body))
    if next(states) != start:
        raise ValueError("Held-out recording starts outside the pinned route")
    if candidate["scope"] != _hash([VERSION, body["scope"]]):
        raise ValueError("Trial and training scopes differ")
    base = dict(trial=trial, authority="descriptive_only")
    if candidate["status"] != "candidate":
        return dict(base, status=candidate["status"], reason=None, verified=0, planned=0)
    guard = RouteGuard(candidate, _capabilities(body["scope"]["action_capabilities"]))
    sequence = 0
    for recorded in body["actions"]:
        sequence += 1
        if guard.propose(next(states), sequence) is None:
            break
        guard.acknowledge(_action(recorded["action"]), delivered=True)
        for _ in recorded["frames"][1:]:
            outcome = next(states)
            sequence += 1
        if not guard.verify(outcome, sequence) or guard.report["status"] == "complete":
            break
    report = guard.report
    if report["status"] == "ready":
        report.update(status="incomplete", reason="trial_ended_before_goal")
    return dict(base, **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--training", required=True, nargs="+")
    parser.add_argument("--trial", required=True)
    parser.add_argument("--goal", required=True)
    parser.add_argument("--max-hops", type=int, default=6)
    args = parser.parse_args()
    try:
        result = replay_route(args.profile, args.training, args.trial, args.goal, max_hops=args.max_hops)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
