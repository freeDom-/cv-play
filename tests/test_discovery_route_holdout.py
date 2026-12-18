from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import pytest

from cvplay import discovery_graph, discovery_route_holdout
from cvplay.actions import ActionCapabilities
from cvplay.discovery_route_holdout import check_held_out_route, main
from cvplay.discovery_route_receipts import make_route_receipt
from cvplay.discovery_states import ORIGIN, _hash
from cvplay.storage import canonical


A, B, C, D = ("a" * 64, "b" * 64, "c" * 64, "d" * 64)
ACTION = dict(kind="tap", key="enter")
S1, S2, TRIAL = ("1" * 32, "2" * 32, "3" * 32)
START = f"{A}:{ORIGIN}"
GOAL = f"{B}:" + _hash([[A, ACTION]])


def row(db, session, elapsed, *, outcomes=(B,), game="test", extra=False, stale=False,
        capture_size=(1920, 1080)):
    scope = dict(game=game, environment="windows", capture_size=capture_size,
                 capture_region=None, image_size=[1280, 720],
                 action_capabilities=ActionCapabilities(("enter",)).describe())
    actions = [dict(action=ACTION, terminal=False, frames=[
        dict(sha256=A, elapsed=0.1),
        *[dict(sha256=digest, elapsed=elapsed + offset) for offset, digest in enumerate(outcomes)]
    ])]
    if extra:
        actions.append(dict(action=ACTION, terminal=False, frames=[
            dict(sha256=B, elapsed=10), dict(sha256=C, elapsed=11)]))
    raw = canonical(dict(scope=scope, initial=dict(sha256=A), actions=actions))
    digest = sha256(raw.encode()).hexdigest()
    with db:
        db.execute("INSERT OR REPLACE INTO discovery_recordings_v1 VALUES (?, ?)", (session, raw))
        db.execute("INSERT OR REPLACE INTO discovery_state_session_v1 VALUES (?, ?)",
                   (session, "0" * 64 if stale else digest))
    return digest


@pytest.fixture
def database(monkeypatch):
    uri = "file:discovery-route-holdout-test?mode=memory&cache=shared"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.executescript("""
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO metadata VALUES ('environment', 'windows');
        """)
        db.execute("CREATE TABLE discovery_recordings_v1 (session TEXT PRIMARY KEY, evidence TEXT NOT NULL)")
        db.execute("CREATE TABLE discovery_state_session_v1 (session TEXT PRIMARY KEY, evidence TEXT NOT NULL)")
        for module in (discovery_graph, discovery_route_holdout):
            monkeypatch.setattr(module, "_connect", lambda _: sqlite3.connect(uri, uri=True))
        row(db, S1, 0.2)
        row(db, S2, 0.3)
        receipt = make_route_receipt("unused", [S1, S2], START, GOAL)
        yield db, receipt


def test_replays_distinct_transition_content_without_claiming_independence(database):
    db, receipt = database
    digest = row(db, TRIAL, 0.4, outcomes=(C, B))
    report = check_held_out_route("unused", receipt.data, receipt.digest, TRIAL)
    assert report["replayed_transitions"] == 1
    assert report["trial_evidence_sha256"] == digest
    assert report["route_receipt_sha256"] == receipt.digest
    assert report["authority"] == "descriptive_only"
    assert not any(report[k] for k in ("verified_delivery", "approved_for_play",
                                       "capture_independence_verified"))


@pytest.mark.parametrize("outcomes,extra", [
    ((B,), False), ((B, B), False), ((B, A, B), False), ((B,), True),
])
def test_clock_changed_padded_and_post_goal_copies_do_not_qualify(database, outcomes, extra):
    db, receipt = database
    row(db, TRIAL, 0.8, outcomes=outcomes, extra=extra)
    with pytest.raises(ValueError, match="no distinct observed transition content"):
        check_held_out_route("unused", receipt.data, receipt.digest, TRIAL)


def test_reordering_or_moving_known_frames_does_not_qualify(database):
    db, _ = database
    # C was observed after the goal, not within the route transition. D was
    # observed on the route before the final B endpoint.
    row(db, S1, 0.2, outcomes=(D, B), extra=True)
    receipt = make_route_receipt("unused", [S1, S2], START, GOAL)
    row(db, TRIAL, 0.8, outcomes=(D, C, B, D, B))
    with pytest.raises(ValueError, match="no distinct observed transition content"):
        check_held_out_route("unused", receipt.data, receipt.digest, TRIAL)


def test_same_session_or_exact_copy_refused(database):
    db, receipt = database
    with pytest.raises(ValueError, match="pinned route source"):
        check_held_out_route("unused", receipt.data, receipt.digest, S1)
    row(db, TRIAL, 0.2)
    with pytest.raises(ValueError, match="duplicates pinned route evidence"):
        check_held_out_route("unused", receipt.data, receipt.digest, TRIAL)


def test_fail_closed_on_stale_scope_or_unexpected_outcome(database):
    db, receipt = database
    row(db, TRIAL, 0.4, outcomes=(C, B), stale=True)
    with pytest.raises(ValueError, match="not indexed"):
        check_held_out_route("unused", receipt.data, receipt.digest, TRIAL)
    row(db, TRIAL, 0.4, outcomes=(C, B), game="another")
    with pytest.raises(ValueError, match="scopes differ"):
        check_held_out_route("unused", receipt.data, receipt.digest, TRIAL)
    row(db, TRIAL, 0.4, outcomes=(C,))
    with pytest.raises(ValueError, match="unexpected_after"):
        check_held_out_route("unused", receipt.data, receipt.digest, TRIAL)


def test_pin_and_current_exact_sources_must_match(database):
    db, receipt = database
    row(db, TRIAL, 0.4, outcomes=(C, B))
    with pytest.raises(ValueError, match="digest mismatch"):
        check_held_out_route("unused", receipt.data, "0" * 64, TRIAL)
    row(db, S1, 0.5)
    with pytest.raises(ValueError, match="no longer matches"):
        check_held_out_route("unused", receipt.data, receipt.digest, TRIAL)


def test_cli_output_and_refusal(database, monkeypatch, capsys):
    db, receipt = database
    row(db, TRIAL, 0.4, outcomes=(C, B))
    monkeypatch.setattr(discovery_route_holdout, "_read_receipt", lambda _: receipt.data)
    args = ["--profile", "unused", "--receipt", "unused.json",
            "--receipt-sha256", receipt.digest, "--trial"]
    main(args + [TRIAL])
    assert json.loads(capsys.readouterr().out)["replayed_transitions"] == 1
    with pytest.raises(SystemExit) as exc_info:
        main(args + [S1])
    assert exc_info.value.code == 2 and capsys.readouterr().out == ""
