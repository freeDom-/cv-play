"""Freeze and select exact, non-executable proposals from pinned route candidates."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from .discovery_candidate_route import (MAX_BYTES as MAX_CANDIDATE_BYTES, _candidate_inputs,
                                         _check_scope, _pin, _verify_candidate_in_snapshot)
from .discovery_evidence import _capabilities
from .discovery_graph import MAX_HOPS, STATE, _edges
from .discovery_planner import _action
from .discovery_route_holdout import _read_local_artifact, _snapshot
from .discovery_states import VERSION
from .storage import canonical

FORMAT = "discovery-route-set-v1"
MAX_MEMBERS = 4
MAX_TRACE_REFERENCES = 32
MAX_SOURCE_ACTIONS = 1024
MAX_PLAN_BYTES = 128 * 1024
MAX_PREFIX_BYTES = 32 * 1024
_FLAGS = dict(authority="descriptive_only", executable=False, approved_for_play=False)
_FIELDS = {"schema_version", "format", "scope", "scope_sha256", "state_encoder", "goal",
           "routes", "blocked", *_FLAGS}
_STEP = {"before", "action", "expected_after"}


@dataclass(frozen=True)
class RouteSet:
    data: bytes

    @property
    def digest(self):
        return sha256(self.data).hexdigest()


def _state(value):
    if type(value) is not str or not STATE.fullmatch(value):
        raise ValueError("Expected an exact contextual discovery state")
    return value


def _key(row):
    return row["before"], canonical(row["action"])


def _step(row, caps):
    if type(row) is not dict or set(row) != _STEP:
        raise ValueError("Invalid contextual route step")
    _state(row["before"])
    _state(row["expected_after"])
    if row["before"][:64] == row["expected_after"][:64]:
        raise ValueError("Route step did not change image")
    caps.authorize(_action(row["action"]))
    return row


def compile_route_set(root, members, *, expected_scope_sha256, goal):
    """Recheck 1–4 exact candidates and union their contradictions in one snapshot."""
    _pin(expected_scope_sha256, "discovery scope")
    _state(goal)
    if type(members) not in (tuple, list) or not 1 <= len(members) <= MAX_MEMBERS:
        raise ValueError("Select one to four pinned route candidates")
    routes, pending, unique, references = [], [], set(), 0
    for data, digest in members:
        bound, trial = _candidate_inputs(data, digest, expected_scope_sha256)
        if digest in unique:
            raise ValueError("Repeated route candidate pin")
        _, _, _, sources, _, member_goal, _ = bound
        if member_goal != goal:
            raise ValueError("Route member targets a different contextual goal")
        unique.add(digest)
        pending.append((digest, data, bound, trial))
        references += len(sources) + 1
        if references > MAX_TRACE_REFERENCES:
            raise ValueError("Route set exceeds recording reference limit")

    scope, traces, action_count = None, {}, 0
    with _snapshot(root) as db:
        for digest, data, bound, trial in sorted(pending):
            _, checked = _verify_candidate_in_snapshot(db, data, bound, trial, expected_scope_sha256)
            if scope is not None and canonical(scope) != canonical(checked.scope):
                raise ValueError("Route members have different scopes")
            scope = checked.scope
            path = [{k: step[k] for k in _STEP} for step in checked.receipt["steps"]]
            routes.append(dict(candidate_sha256=digest, steps=path))
            for session, body in [*checked.sources, (trial, checked.original_trial)]:
                if session not in traces:
                    action_count += len(body["actions"])
                    if action_count > MAX_SOURCE_ACTIONS:
                        raise ValueError("Route set exceeds recorded action limit")
                    traces[session] = body

    # A member's chosen path can omit a contradictory result seen in another
    # member's selected source/trial. Test all those exact actions, not just
    # the union of selected route steps. Counts are not extra evidence.
    edges, _ = _edges(traces.items())
    blocked = sorted({_key(step) for route in routes for step in route["steps"]
                      if len(edges.get(_key(step), ())) != 1})
    payload = dict(schema_version=1, format=FORMAT, scope=scope, scope_sha256=expected_scope_sha256,
                   state_encoder=VERSION, goal=goal, routes=routes,
                   blocked=[dict(before=before, action=json.loads(action)) for before, action in blocked],
                   **_FLAGS)
    data = canonical(payload).encode("utf-8")
    if len(data) > MAX_PLAN_BYTES:
        raise ValueError("Frozen route set exceeds size limit")
    return RouteSet(data)


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


def _json(data):
    return json.loads(data.decode("utf-8"), object_pairs_hook=_unique)


def _plan(data, expected_digest, expected_scope_sha256, goal):
    _pin(expected_digest, "route set")
    _pin(expected_scope_sha256, "discovery scope")
    _state(goal)
    if (type(data) is not bytes or not 1 <= len(data) <= MAX_PLAN_BYTES
            or sha256(data).hexdigest() != expected_digest):
        raise ValueError("Expected bounded route set matching its independent pin")
    plan = _json(data)
    if (type(plan) is not dict or set(plan) != _FIELDS or type(plan["schema_version"]) is not int
            or plan["schema_version"] != 1 or plan["format"] != FORMAT or plan["state_encoder"] != VERSION
            or plan["goal"] != goal or plan["scope_sha256"] != expected_scope_sha256
            or plan["authority"] != "descriptive_only" or plan["executable"] is not False
            or plan["approved_for_play"] is not False
            or canonical(plan).encode("utf-8") != data):
        raise ValueError("Invalid frozen route set format or declared scope")
    _check_scope(plan["scope"], expected_scope_sha256)
    caps = _capabilities(plan["scope"]["action_capabilities"])
    routes = plan["routes"]
    if type(routes) is not list or not 1 <= len(routes) <= MAX_MEMBERS:
        raise ValueError("Invalid frozen member count")
    ids, keys = [], set()
    for route in routes:
        if type(route) is not dict or set(route) != {"candidate_sha256", "steps"}:
            raise ValueError("Invalid frozen route member")
        _pin(route["candidate_sha256"], "route candidate")
        ids.append(route["candidate_sha256"])
        path = route["steps"]
        if type(path) is not list or not 1 <= len(path) <= MAX_HOPS:
            raise ValueError("Invalid frozen route length")
        last, visited = None, {goal}
        for step in path:
            _step(step, caps)
            before = step["before"]
            if before in visited or (last is not None and last != before):
                raise ValueError("Frozen route is discontinuous or revisits a state")
            visited.add(before)
            last = step["expected_after"]
            keys.add(_key(step))
        if last != goal:
            raise ValueError("Frozen route missed declared contextual goal")
    if ids != sorted(set(ids)):
        raise ValueError("Frozen route members are not unique and ordered")
    blocked = plan["blocked"]
    if type(blocked) is not list or len(blocked) > len(keys):
        raise ValueError("Invalid frozen contradiction count")
    pairs = []
    for row in blocked:
        if type(row) is not dict or set(row) != {"before", "action"} or _key(row) not in keys:
            raise ValueError("Invalid frozen contradiction entry")
        pairs.append(_key(row))
    if pairs != sorted(set(pairs)):
        raise ValueError("Frozen contradictions are not unique and ordered")
    return routes, set(pairs), caps


def propose_route_step(data, prefix_data, *, expected_digest, expected_scope_sha256, goal):
    """Return one exact proposal, not a command, for a caller-reported prefix."""
    routes, blocked, caps = _plan(data, expected_digest, expected_scope_sha256, goal)
    if type(prefix_data) is not bytes or not 1 <= len(prefix_data) <= MAX_PREFIX_BYTES:
        raise ValueError("Expected a bounded exact route prefix")
    prefix = _json(prefix_data)
    if (type(prefix) is not dict or set(prefix) != {"start", "steps", "current"} or
            type(prefix["steps"]) is not list or len(prefix["steps"]) > MAX_HOPS):
        raise ValueError("Invalid route prefix")
    here, current = _state(prefix["start"]), _state(prefix["current"])
    history = [_step(step, caps) for step in prefix["steps"]]
    active = [r["steps"] for r in routes if r["steps"][0]["before"] == here]
    base = dict(format="discovery-route-proposal-v1", route_set_sha256=expected_digest,
                scope_sha256=expected_scope_sha256, chronology_verified=False,
                screen_content_verified=False, verified_delivery=False, **_FLAGS)

    def abstain(reason):
        return dict(base, status="abstained", reason=reason, proposal=None)

    if not active:
        return abstain("unexpected_start")
    for offset in range(len(history) + 1):
        if here == goal:
            if offset != len(history) or current != goal:
                return abstain("unexpected_prefix")
            return dict(base, status="matched_goal_state", reason=None, proposal=None)
        if offset == len(history) and current != here:
            return abstain("unexpected_current")
        # Never choose by file order, popularity or path length; also never
        # allow a caller-provided prefix to pass through a prior ambiguity.
        options = {canonical(path[offset]): path[offset] for path in active}
        if len(options) != 1:
            return abstain("ambiguous_next_step")
        step = next(iter(options.values()))
        if _key(step) in blocked:
            return abstain("contradictory_selected_recordings")
        if offset == len(history):
            return dict(base, status="proposal", reason=None, proposal=step)
        if canonical(step) != canonical(history[offset]):
            return abstain("unexpected_prefix")
        here = step["expected_after"]
    raise AssertionError("Bounded route prefix did not resolve")


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    compile_cmd = commands.add_parser("compile")
    compile_cmd.add_argument("--profile", required=True, type=Path)
    compile_cmd.add_argument("--member", action="append", nargs=2, required=True,
                             metavar=("CANDIDATE", "SHA256"))
    propose_cmd = commands.add_parser("propose")
    propose_cmd.add_argument("--route-set", type=Path, required=True)
    propose_cmd.add_argument("--route-set-sha256", required=True)
    propose_cmd.add_argument("--prefix", type=Path, required=True)
    for command in (compile_cmd, propose_cmd):
        command.add_argument("--scope-sha256", required=True)
        command.add_argument("--goal", required=True)
    args = parser.parse_args(argv)
    try:
        scope = dict(expected_scope_sha256=args.scope_sha256, goal=args.goal)
        if args.command == "compile":
            if len(args.member) > MAX_MEMBERS:
                raise ValueError("Too many route members")
            data = [(_read_local_artifact(Path(path), MAX_CANDIDATE_BYTES), pin)
                    for path, pin in args.member]
            result = compile_route_set(args.profile, data, **scope)
            print(result.data.decode("utf-8"), end="")
        else:
            report = propose_route_step(_read_local_artifact(args.route_set, MAX_PLAN_BYTES),
                                        _read_local_artifact(args.prefix, MAX_PREFIX_BYTES),
                                        expected_digest=args.route_set_sha256, **scope)
            print(canonical(report))
    except (OSError, sqlite3.Error):
        parser.error("Could not read the pinned route set inputs")
    except (ValueError, KeyError, TypeError, RecursionError, OverflowError, StopIteration):
        parser.error("Invalid, unsupported or over-budget route set inputs")


if __name__ == "__main__":
    main()
