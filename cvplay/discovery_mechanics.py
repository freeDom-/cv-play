"""Inspect competing outcome hypotheses from indexed native recordings, read-only."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from .actions import ExtendedAction, action_dict
from .contextual_controls import ControlContext, _control_scope, _inspect_scoped, _schedule
from .core import Action
from .discovery_evidence import _capabilities
from .discovery_states import VERSION, _connect, _contexts, _evidence
from .storage import canonical

MAX_SESSIONS = 16
MAX_ACTIONS = 256


def _recorded_action(raw, caps):
    action = Action(raw["key"]) if raw.get("kind") == "tap" else ExtendedAction.parse(raw)
    caps.authorize(action)
    if canonical(action_dict(action)) != canonical(raw):
        raise ValueError("Invalid recorded action")
    return canonical(raw)


def _collect_actions(groups, body, session, caps):
    context = iter(_contexts(body))
    next(context)  # Initial frame, not an issued action.
    for action in body["actions"]:
        before, history = next(context)
        frames = action["frames"]
        for _ in frames[1:]:
            next(context)
        first_change = next((frame["role"] for frame in frames[1:]
                             if frame["sha256"] != before), None)
        reward, source = action["reward"], action["reward_source"]
        if (source == "unknown" and reward is not None or
                source in ("native", "visual_proxy") and
                (type(reward) not in (int, float) or not -1e100 <= reward <= 1e100) or
                source not in ("unknown", "native", "visual_proxy")):
            raise ValueError("Invalid indexed discovery reward")
        key = _recorded_action(action["action"], caps)
        # Import schema v1 uses "native" as a default when an event omits
        # reward_source. Its indexed rows cannot attest to an explicit label.
        attributed_source = "unattributed" if source == "native" else source
        groups[before, history, key].append(dict(
            session=session, step=action["step"], result=frames[1]["sha256"],
            final=frames[-1]["sha256"], recorded_terminal=action["terminal"],
            first_changed_observation=first_change,
            reward_source=attributed_source, indexed_reward_class=source, reward=reward,
        ))


def _hypotheses(observations):
    outcomes = defaultdict(list)
    proxy_rewards = set()
    for row in observations:
        outcomes[row["result"], row["final"], row["recorded_terminal"]].append(row)
        if row["reward_source"] == "visual_proxy":
            proxy_rewards.add(row["reward"])
    return dict(
        competing_visual_outcomes=len(outcomes) > 1,
        conflicting_reward_values={"visual_proxy": len(proxy_rewards) > 1},
        outcomes=[dict(result=result, final=final, recorded_terminal=terminal,
                       observations=rows, source_sessions=len({r["session"] for r in rows}))
                  for (result, final, terminal), rows in sorted(outcomes.items())],
    )


def inspect_mechanics(root, sessions, *, control_offsets_ms=None):
    """Report exact contextual hypotheses, keeping control comparisons separate."""
    if (type(sessions) not in (tuple, list) or not 1 <= len(sessions) <= MAX_SESSIONS or
            any(type(s) is not str for s in sessions) or len(set(sessions)) != len(sessions)):
        raise ValueError("Select 1–16 distinct indexed sessions")
    if control_offsets_ms is not None:
        _schedule(control_offsets_ms)
    groups = defaultdict(list)
    sources = {}
    scope = None
    scope_key = None
    caps = control_scope = None
    action_count = 0
    with closing(_connect(Path(root).resolve())) as db:
        db.execute("BEGIN")
        indexed = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='discovery_state_session_v1'").fetchone()
        if not indexed:
            raise ValueError("Index discovery states before inspecting mechanics")
        for session in sorted(sessions):
            raw = _evidence(db, session)
            digest = sha256(raw.encode()).hexdigest()
            if db.execute("SELECT evidence FROM discovery_state_session_v1 WHERE session=?", (session,)).fetchone() != (digest,):
                raise ValueError("Selected session is not indexed on its current evidence")
            if digest in sources.values():
                raise ValueError("Selected recordings have identical evidence")
            sources[session] = digest
            body = json.loads(raw)
            current = canonical(body["scope"])
            if scope_key is None:
                scope, scope_key = body["scope"], current
                caps = _capabilities(scope["action_capabilities"])
                size = scope["capture_size"]
                if size is None:
                    raise ValueError("Expected verified native capture dimensions")
                control_scope = _control_scope(caps, scope["capture_region"], scope["environment"],
                                               scope["game"], tuple(size), VERSION)
                binding = db.execute("SELECT value FROM metadata WHERE key='environment'").fetchone()
                if binding != (scope["environment"],):
                    raise ValueError("Profile binding does not match the discovery scope")
            elif scope_key != current:
                raise ValueError("Cannot compare different discovery scopes")
            action_count += len(body["actions"])
            if action_count > MAX_ACTIONS:
                raise ValueError("Mechanics action budget exceeded; select fewer sessions")
            _collect_actions(groups, body, session, caps)

        result = []
        for (frame, history, action), observations in sorted(groups.items()):
            # These are independently scheduled passive comparisons, not samples
            # inferred by rounding the imported recording's event clock.
            control = None if control_offsets_ms is None else _inspect_scoped(
                db, control_scope, ControlContext(frame, history), action, control_offsets_ms)
            result.append(dict(frame=frame, history=history, action=json.loads(action),
                               control_comparison=control, **_hypotheses(observations)))
    return dict(scope=scope, state_encoder=VERSION, sources=sources,
                control_offsets_ms=control_offsets_ms, hypotheses=result,
                authority="descriptive_only", causal=False, reward_inferred=False, promotion=False)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--sessions", required=True, nargs="+")
    parser.add_argument("--control-offsets-ms", nargs="+", type=int)
    args = parser.parse_args(argv)
    offsets = None if args.control_offsets_ms is None else tuple(args.control_offsets_ms)
    try:
        report = inspect_mechanics(args.profile, args.sessions, control_offsets_ms=offsets)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(canonical(report))


if __name__ == "__main__":
    main()
