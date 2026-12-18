from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import pytest

from cvplay import discovery_mechanics
from cvplay.actions import ActionCapabilities
from cvplay.contextual_controls import ContextualControlMemory, ControlContext, ControlTrial
from cvplay.core import Action
from cvplay.discovery_mechanics import inspect_mechanics, main
from cvplay.discovery_evidence import import_recording
from cvplay.discovery_states import ORIGIN, VERSION, index_session
from cvplay.storage import Profile, canonical
from test_discovery_evidence import sample


A, B, C = ("a" * 64, "b" * 64, "c" * 64)
S1, S2, S3 = ("1" * 32, "2" * 32, "3" * 32)
CAPS = ActionCapabilities(("enter",))
ACTION = Action("enter")
OFFSETS = (100, 200)


def add_evidence(db, session, outcomes, *, source="unknown", reward=None,
                 capture_size=(1920, 1080), stale=False, twice=False):
    body = dict(
        scope=dict(game="test", environment="windows", capture_region=None,
                   image_size=(1280, 720), capture_size=capture_size,
                   action_capabilities=CAPS.describe()),
        initial=dict(sha256=A),
        actions=[dict(step=0, action=dict(kind="tap", key=ACTION.key), terminal=False,
                      reward=reward, reward_source=source, frames=[
                          dict(sha256=A, role="before", elapsed=0),
                          *[dict(sha256=sha, role="result" if i == 0 else "passive", elapsed=i+1)
                            for i, sha in enumerate(outcomes)]
                      ])],
    )
    if twice:
        body["actions"].append(dict(step=1, action=dict(kind="tap", key=ACTION.key), terminal=False,
                                    reward=None, reward_source="unknown", frames=[
                                        dict(sha256=A, role="before", elapsed=10),
                                        dict(sha256=B, role="result", elapsed=11),
                                    ]))
    raw = canonical(body)
    digest = sha256(raw.encode()).hexdigest()
    with db:
        db.execute("INSERT INTO discovery_recordings_v1 VALUES (?, ?)", (session, raw))
        db.execute("INSERT INTO discovery_state_session_v1 VALUES (?, ?)",
                   (session, "0" * 64 if stale else digest))


@pytest.fixture
def database(monkeypatch):
    uri = "file:discovery-mechanics-test?mode=memory&cache=shared"

    class MemoryProfile(Profile):
        def connect(self):
            return sqlite3.connect(uri, uri=True)

    connect = lambda: sqlite3.connect(uri, uri=True)
    with closing(connect()) as db:
        db.executescript("""
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO metadata VALUES ('environment', 'windows');
            CREATE TABLE discovery_recordings_v1 (session TEXT PRIMARY KEY, evidence TEXT NOT NULL);
            CREATE TABLE discovery_state_session_v1 (session TEXT PRIMARY KEY, evidence TEXT NOT NULL);
        """)
        monkeypatch.setattr(discovery_mechanics, "_connect", lambda _: connect())
        yield db, MemoryProfile.__new__(MemoryProfile)


def test_reports_competing_outcomes_without_conflating_reward_sources(database):
    db, _ = database
    add_evidence(db, S1, (A, B), source="native", reward=0)
    add_evidence(db, S2, (C,), source="visual_proxy", reward=1)
    add_evidence(db, S3, (A,))
    report = inspect_mechanics("unused", [S2, S1, S3])
    hypothesis, = report["hypotheses"]
    assert hypothesis["competing_visual_outcomes"]
    assert hypothesis["conflicting_reward_values"] == {"visual_proxy": False}
    evidence = {row["session"]: row for outcome in hypothesis["outcomes"] for row in outcome["observations"]}
    assert evidence[S1]["first_changed_observation"] == "passive"
    assert evidence[S1]["reward"] == 0 and evidence[S1]["reward_source"] == "unattributed"
    assert evidence[S1]["indexed_reward_class"] == "native"
    assert evidence[S2]["first_changed_observation"] == "result"
    assert evidence[S2]["reward"] == 1 and evidence[S2]["reward_source"] == "visual_proxy"
    assert evidence[S3]["reward"] is None and evidence[S3]["reward_source"] == "unknown"
    assert not any(report[k] for k in ("promotion", "causal", "reward_inferred"))


def test_same_frame_and_action_after_a_different_history_stays_separate(database):
    db, _ = database
    add_evidence(db, S1, (A,), twice=True)
    results = inspect_mechanics("unused", [S1])["hypotheses"]
    assert len(results) == 2
    assert {hypothesis["frame"] for hypothesis in results} == {A}
    assert len({hypothesis["history"] for hypothesis in results}) == 2
    assert not any(hypothesis["competing_visual_outcomes"] for hypothesis in results)


@pytest.mark.parametrize("source,conflict", [("native", False), ("visual_proxy", True)])
def test_reports_conflicts_only_for_attributed_reward_sources(database, source, conflict):
    db, _ = database
    add_evidence(db, S1, (B,), source=source, reward=0)
    add_evidence(db, S2, (B,), source=source, reward=1)
    result, = inspect_mechanics("unused", [S1, S2])["hypotheses"]
    assert not result["competing_visual_outcomes"]
    assert result["conflicting_reward_values"] == {"visual_proxy": conflict}
    assert result["outcomes"][0]["source_sessions"] == 2


@pytest.mark.parametrize("reward,label,indexed,reported", [
    (7, None, "native", "unattributed"),
    (7, "native", "native", "unattributed"),
    (7, "visual_proxy", "visual_proxy", "visual_proxy"),
    (None, None, "unknown", "unknown"),
])
def test_reward_attribution_through_native_recording_import_and_index(tmp_path, reward, label, indexed, reported):
    profile, rec, _ = sample(tmp_path, passive=False, reward=reward, reward_source=label)
    assert import_recording(profile.root, rec.id, "test")["status"] == "imported"
    index_session(profile.root, rec.id)
    with closing(profile.connect()) as db:
        raw, = db.execute("SELECT evidence FROM discovery_recordings_v1 WHERE session=?", (rec.id,)).fetchone()
    assert json.loads(raw)["actions"][0]["reward_source"] == indexed
    group, = inspect_mechanics(profile.root, [rec.id])["hypotheses"]
    outcome, = group["outcomes"]
    row, = outcome["observations"]
    assert row["reward"] == reward and row["reward_source"] == reported
    assert row["indexed_reward_class"] == indexed


def test_scoped_passive_comparison_uses_explicit_exact_schedule(database):
    db, profile = database
    add_evidence(db, S1, (B,))
    memory = ContextualControlMemory(profile, CAPS, None, game="test",
                                     capture_size=(1920, 1080), encoder=VERSION)
    context = ControlContext(A, ORIGIN)
    for n in (1, 2):
        memory.commit(f"{n:064x}", [ControlTrial(context, ACTION, OFFSETS, (B, B)),
                                  ControlTrial(context, None, OFFSETS, (A, A))])
    no_schedule, = inspect_mechanics("unused", [S1])["hypotheses"]
    assert no_schedule["control_comparison"] is None
    match, = inspect_mechanics("unused", [S1], control_offsets_ms=OFFSETS)["hypotheses"]
    assert match["control_comparison"]["status"] == "observed_difference"
    assert match["control_comparison"]["observed_after"] == B
    assert match["control_comparison"]["active_recordings"] == 2
    assert len(match["outcomes"][0]["observations"]) == 1
    other, = inspect_mechanics("unused", [S1], control_offsets_ms=(200, 400))["hypotheses"]
    assert other["control_comparison"]["status"] == "insufficient_repeats"


def test_rejects_mixed_unverified_and_stale_capture_evidence(database):
    db, _ = database
    add_evidence(db, S1, (A,))
    add_evidence(db, S2, (A,), capture_size=(1440, 900))
    with pytest.raises(ValueError, match="different discovery scopes"):
        inspect_mechanics("unused", [S1, S2])
    add_evidence(db, S3, (A,), capture_size=None)
    with pytest.raises(ValueError, match="verified native capture dimensions"):
        inspect_mechanics("unused", [S3])
    with db:
        db.execute("UPDATE discovery_state_session_v1 SET evidence=?", ("0" * 64,))
    with pytest.raises(ValueError, match="not indexed"):
        inspect_mechanics("unused", [S1])


def test_cli_outputs_the_same_read_only_report(database, capsys):
    db, _ = database
    add_evidence(db, S1, (A,))
    assert db.execute("SELECT name FROM sqlite_master WHERE name LIKE 'contextual_control%'").fetchall() == []
    main(["--profile", "unused", "--sessions", S1, "--control-offsets-ms", "100", "200"])
    output = json.loads(capsys.readouterr().out)
    assert output["hypotheses"][0]["control_comparison"]["status"] == "insufficient_repeats"
    assert db.execute("SELECT name FROM sqlite_master WHERE name LIKE 'contextual_control%'").fetchall() == []
