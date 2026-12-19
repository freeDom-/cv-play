"""Public age-review annotations for an explicitly checked route only."""
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from uuid import uuid4

import pytest

from cvplay.app_profiles import ManagedProfiles
from cvplay.cli import main
from cvplay import discovery_route_holdout as holdout
from cvplay import discovery_route_qualification as fixture


MAIN = Path(__file__).resolve().parents[1]


def _cli(root, *options, operation="recording-retention-plan"):
    return subprocess.run(
        [sys.executable, "-B", "-m", "cvplay.cli", "workspace-storage", operation,
         "--workspace", str(root), "--keep", "1", "--older-than-days", "1", *map(str, options)],
        cwd=MAIN, text=True, capture_output=True, timeout=30,
    )


def _result(root, *options):
    r = _cli(root, *options)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _profile(workspace, label):
    caps = fixture._CAPS.describe()
    return ManagedProfiles(workspace).create({
        "label": label, "game": fixture._EVIDENCE_FORMAT_ENV,
        "capabilities": {key: caps[key] for key in ("keys", "extended", "buttons")},
    })["id"]


@pytest.fixture
def recorded(tmp_path):
    root = tmp_path / "workspace"
    selected = _profile(root, "Selected disposable fixture")
    profile = root / "profiles" / selected
    other = _profile(root, "Other scope inventory")
    other_profile = root / "profiles" / other
    candidate = fixture._train_fixture(profile)
    # This file is explicitly selected and does not have to reside in the managed workspace.
    artifact = tmp_path / "picked.json"
    artifact.write_bytes(candidate.data)
    payload = json.loads(candidate.data)
    source_a, source_b = [pin["session"] for pin in payload["route_receipt"]["sources"]]
    trial = payload["offline_replay"]["trial"]
    return root, selected, profile, other, other_profile, artifact, candidate.digest, source_a, source_b, trial


def _args(selected, artifact, digest, scope=fixture._SCOPE):
    return "--route-pins", selected, artifact, digest, scope


def _age(root, session, stamp):
    os.utime(root / "sessions" / session / "events.jsonl", (stamp, stamp))


def test_review_checks_exact_selected_paths_without_changing_age_policy(recorded):
    root, selected, profile, other, other_profile, artifact, digest, a, b, trial = recorded
    duplicate_paths = []
    for i in range(22):
        name = uuid4().hex
        duplicate_paths.append(name)
        shutil.copytree(profile / "sessions" / a, profile / "sessions" / name)
        _age(profile, name, 1_000_000_010 + i)
    # Identical complete recordings even at the same relative session ID in
    # another managed profile never inherit the selected profile's pin.
    for session in (a, trial):
        shutil.copytree(profile / "sessions" / session, other_profile / "sessions" / session)
    _age(other_profile, a, 1_000_000_000)
    _age(profile, a, 1_000_000_000)
    _age(profile, b, 1_000_000_100)
    base = _result(root)
    augmented = _result(root, *_args(selected, artifact, digest))
    view = augmented["verified_route_pin_view"]
    assert view["profile"] == selected and view["candidate_sha256"] == digest
    assert view["profile_index_evidence_matches"] and not view["raw_recording_paths_verified"]
    assert view["other_references"] == "not_checked_for_other_references"
    assert not view["identical_bytes_elsewhere_replace_pinned_path"]
    assert view["reclaimable_bytes"] is view["external_backup_bytes"] is None
    assert view["review_bytes_basis"] == "logical_paths"
    assert view["pins"] == [
        dict(session=a, role="source", inventory_status="listed_in_age_review"),
        dict(session=b, role="source", inventory_status="truncated_from_age_review"),
        dict(session=trial, role="heldout_trial", inventory_status="not_in_age_review"),
    ]
    listed = {g["profile"]:g["review_sessions"] for g in augmented["profiles"]}
    assert listed[selected][0]["verified_route_pin_role"] == "source"
    assert listed[selected][0]["session"] == a
    assert len(listed[selected]) == 20
    assert all(r["session"] in duplicate_paths and "verified_route_pin_role" not in r for r in listed[selected][1:])
    assert listed[other][0]["session"] == a and "verified_route_pin_role" not in listed[other][0]
    unannotated = deepcopy(augmented)
    del unannotated["verified_route_pin_view"]
    for entry in unannotated["profiles"]:
        for row in entry["review_sessions"]:
            row.pop("verified_route_pin_role", None)
    assert unannotated == base
    assert not augmented["delete_eligible"] and not augmented["dependency_analysis_complete"]


def test_reports_indexed_pin_when_disposable_workspace_copy_lacks_raw_directory(recorded, tmp_path):
    root, selected, profile, _, _, artifact, digest, a, _, _ = recorded
    original = profile / "sessions" / a
    expected = {p.name: sha256(p.read_bytes()).hexdigest() for p in original.iterdir()}
    clone = tmp_path / "without-source"
    shutil.copytree(root, clone, ignore=lambda directory, _: {a} if Path(directory)==original.parent else set())
    result = _result(clone, *_args(selected, artifact, digest))
    view = result["verified_route_pin_view"]
    assert view["profile_index_evidence_matches"] and not view["raw_recording_paths_verified"]
    assert next(pin for pin in view["pins"] if pin["session"]==a)["inventory_status"]=="not_seen"
    assert expected == {p.name: sha256(p.read_bytes()).hexdigest() for p in original.iterdir()}
    assert result["delete_eligible"] == [] and result["dependency_analysis_complete"] is False


@pytest.mark.parametrize("invalid", [
    "other_profile", "unknown_profile", "scope", "digest", "missing", "corrupt", "wrong_operation",
])
def test_bad_candidate_input_fails_without_emitting_partial_report(recorded, tmp_path, invalid):
    root, selected, _, other, _, artifact, digest, _, _, _ = recorded
    scope = fixture._SCOPE
    operation = "recording-retention-plan"
    if invalid == "other_profile":
        selected = other
    elif invalid == "unknown_profile":
        selected = uuid4().hex
    elif invalid == "scope":
        scope = "0"*64
    elif invalid == "digest":
        digest = "0"*64
    elif invalid == "missing":
        artifact = tmp_path / "not-present.json"
    elif invalid == "corrupt":
        artifact = tmp_path / "bad.json"
        artifact.write_bytes(b'{"schema_version":1,"format":"discovery-candidate-route-v1"}')
        digest = sha256(artifact.read_bytes()).hexdigest()
    else:
        operation = "usage"
    result = _cli(root, *_args(selected, artifact, digest, scope), operation=operation)
    assert result.returncode == 2 and not result.stdout
    assert str(artifact) not in result.stderr and digest not in result.stderr

@pytest.mark.parametrize("as_text", [False, True])
def test_bad_large_binding_is_not_returned_to_retention_reader(recorded, monkeypatch, capsys, as_text):
    root, selected, profile, _, _, artifact, digest, *_ = recorded
    expression = "CAST(zeroblob(8388608) AS TEXT)" if as_text else "zeroblob(8388608)"
    with closing(sqlite3.connect(profile / "knowledge.sqlite3")) as db, db:
        db.execute(f"UPDATE metadata SET value={expression} WHERE key='environment'")
        assert db.execute("SELECT length(CAST(value AS BLOB)) FROM metadata WHERE key='environment'").fetchone()==(8388608,)

    original = holdout._connect
    columns = []

    def inspecting_connect(*args, **kwargs):
        db = original(*args, **kwargs)

        def inspect(cursor, row):
            columns.extend(column[0] for column in cursor.description)
            assert all(not isinstance(value, (bytes, str)) or len(value) <= 1024**2 for value in row)
            return row

        db.row_factory = inspect
        return db

    monkeypatch.setattr(holdout, "_connect", inspecting_connect)
    with pytest.raises(SystemExit) as exc:
        main(["workspace-storage", "recording-retention-plan", "--workspace", str(root),
              *map(str,_args(selected, artifact, digest))])
    assert exc.value.code==2
    captured = capsys.readouterr()
    assert not captured.out and "Cannot verify selected route pins" in captured.err
    assert "value" not in columns and columns  # Candidate verifier really reached the instrumented reader.


@pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16LE", "UTF-16BE"])
def test_profile_binding_checks_exact_typed_text_across_sqlite_encodings(encoding):
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(f"PRAGMA encoding='{encoding}'")
        db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT COLLATE NOCASE)")
        db.execute("INSERT INTO metadata VALUES ('environment', 'linux-x11')")
        assert holdout._has_profile_binding(db, "linux-x11")
        assert not holdout._has_profile_binding(db, "LINUX-X11")
        for value in (b"linux-x11", "linux-x11\x00", None):
            db.execute("UPDATE metadata SET value=? WHERE key='environment'", (value,))
            assert not holdout._has_profile_binding(db, "linux-x11")
