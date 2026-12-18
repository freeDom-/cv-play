"""Descriptive screen transitions and bounded, non-dispatching route proposals."""
from collections import defaultdict, deque
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import json
import re

from .discovery_states import VERSION, _connect, _contexts, _evidence, _hash
from .storage import canonical

MAX_SESSIONS = 16
MAX_HOPS = 12
MAX_VISITS = 512
MIN_SUPPORT = 2
STATE = re.compile(r"[0-9a-f]{64}:[0-9a-f]{64}")


def _key(observation):
    return ":".join(observation)


def _edges(traces):
    """Keep competing results, including visually unchanged actions."""
    graph = defaultdict(lambda: defaultdict(set))
    nodes = set()
    for session, body in traces:
        observations = iter(_contexts(body))
        nodes.add(_key(next(observations)))
        for action in body["actions"]:
            source = _key(next(observations))
            target = source
            for _ in action["frames"][1:]:
                target = _key(next(observations))
            nodes.update((source, target))
            graph[source, canonical(action["action"])][target, action["terminal"]].add(session)
    return graph, nodes


def _route(traces, start, goal, limit):
    edges, nodes = _edges(traces)
    if start not in nodes or goal not in nodes:
        return dict(status="unknown", steps=[])
    if start == goal:
        return dict(status="at_goal", steps=[])
    adjacency = defaultdict(list)
    for (source, action), targets in edges.items():
        # A conflicting outcome blocks this action, even when the most
        # frequent result met the support threshold.
        if len(targets) != 1:
            continue
        ((target, terminal), support), = targets.items()
        if len(support) < MIN_SUPPORT or source[:64] == target[:64] or (terminal and target != goal):
            continue
        adjacency[source].append((target, action, sorted(support)))
    for moves in adjacency.values():
        moves.sort()
    queue = deque([(start, [])])
    seen = {start}
    while queue:
        node, path = queue.popleft()
        if len(path) >= limit:
            continue
        for target, action, support in adjacency[node]:
            if target in seen:
                continue
            if len(seen) >= MAX_VISITS:
                return dict(status="search_budget", steps=[])
            step = dict(before=node, action=json.loads(action), expected_after=target, sessions=support)
            route = [*path, step]
            if target == goal:
                return dict(status="candidate", steps=route)
            seen.add(target)
            queue.append((target, route))
    return dict(status="no_supported_route", steps=[])


def _route_evidence_in_snapshot(db, sessions, start, goal, max_hops):
    """Build a route and its source receipts inside the caller's read transaction."""
    if (type(sessions) not in (tuple, list) or not 1 <= len(sessions) <= MAX_SESSIONS or
            any(type(s) is not str for s in sessions) or len(set(sessions)) != len(sessions)):
        raise ValueError("Select 1–16 distinct indexed sessions")
    if type(max_hops) is not int or not 1 <= max_hops <= MAX_HOPS:
        raise ValueError("Invalid discovery route hop limit")
    if any(type(state) is not str or not STATE.fullmatch(state) for state in (start, goal)):
        raise ValueError("Expected SHA256:context for both discovery states")
    traces = []
    receipts = []
    scope = None
    indexed = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='discovery_state_session_v1'").fetchone()
    if not indexed:
        raise ValueError("Index discovery states before planning")
    for session in sorted(sessions):
        raw = _evidence(db, session)
        receipt = db.execute("SELECT evidence FROM discovery_state_session_v1 WHERE session=?", (session,)).fetchone()
        digest = sha256(raw.encode()).hexdigest()
        if receipt != (digest,):
            raise ValueError("Selected session is not indexed on its current evidence")
        body = json.loads(raw)
        current = _hash([VERSION, body["scope"]])
        if scope is not None and current != scope:
            raise ValueError("Cannot combine sessions from different discovery scopes")
        scope = current
        traces.append((session, body))
        receipts.append(dict(session=session, evidence_sha256=digest))
    result = dict(_route(traces, start, goal, max_hops), scope=scope,
                  authority="descriptive_only", requires_observation_after_each_action=True)
    return result, receipts, traces


def _route_evidence(root, sessions, start, goal, max_hops):
    """Build the route and read its source receipts in one database snapshot."""
    with closing(_connect(Path(root).resolve())) as db:
        db.execute("BEGIN")
        result, receipts, _ = _route_evidence_in_snapshot(db, sessions, start, goal, max_hops)
    return result, receipts


def suggest_route(root, sessions, start, goal, *, max_hops=6):
    """Rebuild the descriptive graph from the selected, indexed recordings."""
    result, _ = _route_evidence(root, sessions, start, goal, max_hops)
    return result
