from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import pytest

from cvplay import discovery_graph
from cvplay.discovery_route_receipts import main, make_route_receipt
from cvplay.discovery_states import ORIGIN, VERSION, _hash
from cvplay.storage import canonical


A, B, C = ("a" * 64, "b" * 64, "c" * 64)
ACTION = {"kind": "tap", "key": "enter"}
S1, S2, S3 = ("1" * 32, "2" * 32, "3" * 32)
START = f"{A}:{ORIGIN}"
GOAL = f"{B}:" + _hash([[A, ACTION]])


@pytest.fixture
def database(monkeypatch):
    # Separate connections to the same snapshot source, like a native profile.
    uri = "file:discovery-route-receipts-test?mode=memory&cache=shared"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("CREATE TABLE discovery_recordings_v1 (session TEXT PRIMARY KEY, evidence TEXT NOT NULL)")
        db.execute("CREATE TABLE discovery_state_session_v1 (session TEXT PRIMARY KEY, evidence TEXT NOT NULL)")
        monkeypatch.setattr(discovery_graph, "_connect", lambda _: sqlite3.connect(uri, uri=True))
        yield db


def add_source(db, session, elapsed, *, before=A, after=B, game="test", indexed=True):
    raw = canonical(dict(
        scope=dict(game=game, environment="windows", capture_size=[1920, 1080]),
        initial=dict(sha256=before),
        actions=[dict(action=ACTION, terminal=False, frames=[
            dict(sha256=before, elapsed=0.1), dict(sha256=after, elapsed=elapsed),
        ])],
    ))
    digest = sha256(raw.encode()).hexdigest()
    with db:
        db.execute("INSERT INTO discovery_recordings_v1 VALUES (?, ?)", (session, raw))
        db.execute("INSERT INTO discovery_state_session_v1 VALUES (?, ?)",
                   (session, digest if indexed else "0" * 64))
    return dict(session=session, evidence_sha256=digest)


def test_pins_all_selected_evidence_and_orders_it_deterministically(database):
    first = add_source(database, S1, 0.2)
    second = add_source(database, S2, 0.3)
    third = add_source(database, S3, 0.4, before=C)
    receipt = make_route_receipt("unused", [S2, S3, S1], START, GOAL)
    assert receipt == make_route_receipt("unused", [S1, S2, S3], START, GOAL)
    assert receipt.digest == sha256(receipt.data).hexdigest()
    payload = json.loads(receipt.data)
    assert payload["sources"] == [first, second, third]
    assert payload["state_encoder"] == VERSION
    assert payload["discovery_scope_sha256"] == _hash(
        [VERSION, {"game": "test", "environment": "windows", "capture_size": [1920, 1080]}])
    assert payload["steps"] == [
        dict(before=START, action=ACTION, expected_after=GOAL, sessions=[S1, S2])]
    assert payload["authority"] == "descriptive_only"
    assert payload["verified_delivery"] is False
    assert payload["approved_for_play"] is False


def test_insufficient_and_conflicting_outcomes_emit_no_receipt(database):
    add_source(database, S1, 0.2)
    with pytest.raises(ValueError, match="no_supported_route"):
        make_route_receipt("unused", [S1], START, GOAL)
    add_source(database, S2, 0.3)
    add_source(database, S3, 0.4, after=C)
    with pytest.raises(ValueError, match="no_supported_route"):
        make_route_receipt("unused", [S1, S2, S3], START, GOAL)


def test_cross_scope_and_unmatched_receipt_fail_closed(database):
    add_source(database, S1, 0.2)
    add_source(database, S2, 0.3, game="other")
    add_source(database, S3, 0.4, indexed=False)
    with pytest.raises(ValueError, match="different discovery scopes"):
        make_route_receipt("unused", [S1, S2], START, GOAL)
    with pytest.raises(ValueError, match="not indexed on its current evidence"):
        make_route_receipt("unused", [S1, S3], START, GOAL)


def test_duplicate_evidence_does_not_count_as_support(database):
    add_source(database, S1, 0.2)
    add_source(database, S2, 0.2)
    with pytest.raises(ValueError, match="Duplicate route source evidence"):
        make_route_receipt("unused", [S1, S2], START, GOAL)


def test_cli_refusal_writes_no_receipt_and_success_emits_exact_bytes(database, capsys):
    add_source(database, S1, 0.2)
    add_source(database, S2, 0.3)
    args = ["--profile", "unused", "--start", START, "--goal", GOAL, "--sessions"]
    with pytest.raises(SystemExit) as error:
        main(args + [S1])
    assert error.value.code == 2
    assert capsys.readouterr().out == ""
    main(args + [S2, S1])
    out = capsys.readouterr()
    assert out.err == ""
    assert out.out.encode() == make_route_receipt("unused", [S1, S2], START, GOAL).data
