"""Test-owned route/scheduler design probe; no production route admission."""
from collections import deque
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
import sqlite3
import threading

import pytest
from PIL import Image

from cvplay import capture_stream, discovery_graph, discovery_route_holdout, hybrid, visual_exploration
from cvplay.actions import ActionCapabilities, action_dict
from cvplay.core import Action, Observation, Outcome
from cvplay.discovery_candidate_route import compile_candidate_route, verify_candidate_route
from cvplay.discovery_planner import RouteGuard
from cvplay.discovery_route_receipts import make_route_receipt
from cvplay.discovery_states import ORIGIN, _hash
from cvplay.hybrid import DispatchInterrupted, Reasoner, run_hybrid
from cvplay.storage import canonical


GEOMETRY = (0, 0, 20, 20)
IMAGES = [Observation.from_image(Image.new("RGB", (20, 20), color))
          for color in ("red", "green", "blue", "yellow", "purple")]
A, B, C, D, UNKNOWN = [obs.digest for obs in IMAGES]
ENTER, UP = Action("enter"), Action("up")
CAPS = ActionCapabilities(("enter", "up"))
START = f"{A}:{ORIGIN}"
GOAL = f"{C}:" + _hash([[A, action_dict(ENTER)], [B, action_dict(ENTER)]])


@pytest.fixture
def candidate(monkeypatch):
    # This synthetic profile is solely test data for the native-qualified
    # format. No input adapter is created and there is no public demo route.
    uri = "file:discovery-hybrid-fixture?mode=memory&cache=shared"
    connect = lambda: sqlite3.connect(uri, uri=True)
    scope = dict(game="fixture", environment="windows", capture_region=None,
                 image_size=[20, 20], capture_size=[20, 20], action_capabilities=CAPS.describe())

    def action(before, *after):
        return dict(action=action_dict(ENTER), terminal=False,
                    frames=[dict(sha256=digest) for digest in (before, *after)])

    with closing(connect()) as db:
        db.executescript("""
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO metadata VALUES ('environment', 'windows');
            CREATE TABLE discovery_recordings_v1 (session TEXT PRIMARY KEY, evidence TEXT NOT NULL);
            CREATE TABLE discovery_state_session_v1 (session TEXT PRIMARY KEY, evidence TEXT NOT NULL);
        """)
        for module in (discovery_graph, discovery_route_holdout):
            monkeypatch.setattr(module, "_connect", lambda _: connect())
        sessions = ["1" * 32, "2" * 32, "3" * 32]
        for session, first in zip(sessions, [(B,), (D, B), (UNKNOWN, B)]):
            raw = canonical(dict(scope=scope, initial=dict(sha256=A),
                                 actions=[action(A, *first), action(B, C)]))
            with db:
                db.execute("INSERT INTO discovery_recordings_v1 VALUES (?, ?)", (session, raw))
                db.execute("INSERT INTO discovery_state_session_v1 VALUES (?, ?)",
                           (session, sha256(raw.encode()).hexdigest()))
        receipt = make_route_receipt("unused", sessions[:2], START, GOAL)
        pin = json.loads(receipt.data)["discovery_scope_sha256"]
        result = compile_candidate_route("unused", receipt.data, receipt_sha256=receipt.digest,
                                         expected_scope_sha256=pin, trial=sessions[2])
        yield result, pin


class FixtureClock:
    def __init__(self):
        self.now = 1.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        assert seconds >= 0
        self.now += seconds


class OfflineFixture:
    allowed_keys = CAPS.keys
    action_capabilities = CAPS

    def __init__(self, *, stale=False, changed_recapture=False, wrong_post=False):
        self.clock = FixtureClock()
        self.stale = stale
        self.changed_recapture = changed_recapture
        self.wrong_post = wrong_post
        self.state = 0
        self.owner = threading.get_ident()
        self.captures = []
        self.deliveries = []
        self.closed = False

    def observe(self):
        assert self.owner == threading.get_ident()
        recapture = len(self.captures) == 1
        if self.stale and recapture:
            # Keep mailbox timestamps ordered while the original proposal ages out.
            self.clock.sleep(.15)
        image = UNKNOWN if self.changed_recapture and recapture else IMAGES[self.state].digest
        obs = next(obs for obs in IMAGES if obs.digest == image)
        self.captures.append(image)
        return replace(obs, captured_at=self.clock.monotonic(), geometry=GEOMETRY)

    def act(self, action):
        assert self.owner == threading.get_ident()
        before = IMAGES[self.state].digest
        self.deliveries.append((before, action))
        if action == ENTER:
            self.state = 4 if self.wrong_post else self.state + 1
        else:
            assert action == UP  # Test prelude: an actual unchanged transition.
        return Outcome()

    def close(self):
        self.closed = True


class FixtureRecording:
    def __init__(self, *, cancel_on_request=False):
        self.cancel_on_request = cancel_on_request
        self.cancelled = False
        self.events = []

    def frame(self, obs):
        return obs.digest

    def event(self, event, **values):
        self.events.append((event, values))
        if event == "action_request" and self.cancel_on_request:
            self.cancelled = True


class FixtureConsent:
    """Private one-shot test permission, not an operator approval implementation."""
    def __init__(self, env, artifact_sha256):
        assert type(env) is OfflineFixture
        self.env = env
        self.artifact_sha256 = artifact_sha256
        self.used = False

    def consume(self, env, sha256):
        if self.used or self.env is not env or self.artifact_sha256 != sha256:
            raise ValueError("Missing or spent exact fixture consent")
        self.used = True


class FixtureRoutePolicy:
    """Deliberate *test-only* replacement of Hybrid's VisualExplorer type gate."""
    adaptive = False
    hints = None

    def __init__(self, env, route):
        self.env = env
        self.caps = env.action_capabilities
        self.guard = RouteGuard(dict(route, status="candidate"), self.caps)
        self.sequence = 0
        # The fixture records actual prior deliveries. Do not copy route
        # history, even when a prior action leaves the same pixels.
        self.trail = deque(((before, action_dict(action)) for before, action in env.deliveries), maxlen=2)
        self.seen_deliveries = len(env.deliveries)
        self.started = False
        self.actions = 0
        self.reason = None

    def start(self):
        self.started = True

    def _seen(self, obs):
        assert obs.geometry == GEOMETRY
        assert 0 <= self.env.clock.monotonic() - obs.captured_at <= 1
        self.sequence += 1
        history = _hash(list(self.trail)) if self.trail else ORIGIN
        return f"{obs.digest}:{history}", self.sequence

    def propose(self, obs, caps):
        assert caps == self.caps
        action = self.guard.propose(*self._seen(obs))
        self.reason = self.guard.report["reason"]
        return action

    def observe(self, before, action, after):
        # The isolated fixture verifies that it actually accepted the exact
        # action. A native transport ack would not prove game delivery.
        delivered = self.env.deliveries[self.seen_deliveries:] == [(before.digest, action)]
        self.guard.acknowledge(action, delivered=delivered)
        if delivered:
            self.seen_deliveries += 1
            self.trail.append((before.digest, action_dict(action)))
        if self.guard.verify(*self._seen(after)):
            self.actions += 1
        return self.guard.report

    def report(self):
        return self.guard.report


def exercise(candidate, env, monkeypatch, *, consent=None, substitute_gate=True,
             cancel_on_request=False, max_age_ms=1000):
    artifact, scope = candidate
    consent = consent or FixtureConsent(env, artifact.digest)
    consent.consume(env, artifact.digest)
    checked = verify_candidate_route("unused", artifact.data, expected_digest=artifact.digest,
                                     expected_scope_sha256=scope)
    policy = FixtureRoutePolicy(env, json.loads(checked.data)["route_receipt"])
    recording = FixtureRecording(cancel_on_request=cancel_on_request)

    def forbidden(*_args, **_kwargs):
        pytest.fail("Model/fallback activity in the model-free fixture")

    # Patch module-local clocks, not the global clock or admission predicates.
    monkeypatch.setattr(hybrid, "time", env.clock)
    monkeypatch.setattr(capture_stream, "time", env.clock)
    if substitute_gate:
        # Keep production module files/broker unchanged. This test substitutes
        # only the allowed policy type, not freshness, capture or dispatch.
        monkeypatch.setattr(visual_exploration, "VisualExplorer", FixtureRoutePolicy)
    monkeypatch.setattr(Reasoner, "submit", forbidden)
    try:
        result = run_hybrid(env, (), forbidden, seconds=.6, interval_ms=10, max_actions=2,
                            max_requests=0, max_age_ms=max_age_ms, local_policy=policy,
                            expected_capabilities=CAPS, recording=recording,
                            cancelled=lambda: recording.cancelled)
    except DispatchInterrupted as exc:
        if not cancel_on_request:
            raise
        return exc, policy, recording
    assert result["reasoning_requests"] == result["reasoning_actions"] == 0
    assert result["promotion"] is False
    assert not any(row.get("learning_staged") for _, row in recording.events)
    return result, policy, recording


def test_unmodified_production_policy_gate_rejects_route(candidate, monkeypatch):
    env = OfflineFixture()
    with pytest.raises(ValueError, match="Invalid supervised exploration scope"):
        exercise(candidate, env, monkeypatch, substitute_gate=False)
    assert env.closed and env.captures == env.deliveries == []


def test_two_hop_actual_recapture_history_and_postconditions(candidate, monkeypatch):
    env = OfflineFixture()
    consent = FixtureConsent(env, candidate[0].digest)
    result, policy, recording = exercise(candidate, env, monkeypatch, consent=consent)
    assert env.closed and policy.report()["status"] == "complete" and result["actions"] == 2
    assert env.captures == [A, A, B, B, B, C]
    assert env.deliveries == [(A, ENTER), (B, ENTER)]
    assert list(policy.trail) == [(A, action_dict(ENTER)), (B, action_dict(ENTER))]
    assert [row["after"] for event, row in recording.events if event == "action_result"] == [B, C]
    with pytest.raises(ValueError, match="spent exact fixture consent"):
        exercise(candidate, env, monkeypatch, consent=consent)


def test_same_pixels_wrong_actual_history_never_dispatch(candidate, monkeypatch):
    env = OfflineFixture()
    env.act(UP)
    result, policy, _ = exercise(candidate, env, monkeypatch)
    assert policy.report()["reason"] == "unexpected_before"
    assert result["actions"] == 0 and env.deliveries == [(A, UP)] and env.closed


@pytest.mark.parametrize("stale,changed_recapture", [(True, False), (False, True)])
def test_stale_or_changed_recapture_never_dispatch(candidate, monkeypatch, stale, changed_recapture):
    env = OfflineFixture(stale=stale, changed_recapture=changed_recapture)
    compared = []
    real_match = hybrid.match_observation

    def observe_match(proposal, recapture, action, *, guarded):
        match = real_match(proposal, recapture, action, guarded=guarded)
        compared.append((proposal.digest, recapture.digest, action, guarded, match))
        return match

    monkeypatch.setattr(hybrid, "match_observation", observe_match)
    result, _, recording = exercise(candidate, env, monkeypatch, max_age_ms=100)
    assert env.captures[:2] == [A, UNKNOWN if changed_recapture else A]
    assert compared == ([(A, UNKNOWN, ENTER, False, None)] if changed_recapture else [])
    assert not any(event == "action_request" for event, _ in recording.events)
    assert result["stale_skips"] == 1
    assert result["actions"] == 0 and env.deliveries == [] and env.closed


def test_cancel_after_action_record_stops_before_dispatch(candidate, monkeypatch):
    env = OfflineFixture()
    result, policy, recording = exercise(candidate, env, monkeypatch, cancel_on_request=True)
    assert any(event == "action_request" for event, _ in recording.events)
    assert any(event == "action_skipped" and row["dispatch_refusal"] == "cancelled"
               for event, row in recording.events)
    assert not any(event == "action_result" for event, _ in recording.events)
    assert isinstance(result, DispatchInterrupted) and result.reason == "cancelled"
    assert env.deliveries == [] and env.closed and policy.report()["verified"] == 0


def test_wrong_actual_postcondition_stops_second_action(candidate, monkeypatch):
    env = OfflineFixture(wrong_post=True)
    result, policy, _ = exercise(candidate, env, monkeypatch)
    assert policy.report()["reason"] == "unexpected_after" and policy.report()["verified"] == 0
    assert result["actions"] == 1 and env.deliveries == [(A, ENTER)] and env.closed
