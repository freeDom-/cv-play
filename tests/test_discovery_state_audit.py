from contextlib import closing
from hashlib import sha256
import json
import subprocess
import sys

import pytest

from cvplay import discovery_state_audit as audit
from cvplay.discovery_evidence import import_recording
from cvplay.discovery_states import ORIGIN, index_session, query_image
from cvplay.storage import canonical
from test_discovery_evidence import sample


def _index(root, recording):
    import_recording(root, recording.id, "game")
    index_session(root, recording.id)


def _cli(root):
    return subprocess.run([sys.executable, "-m", "cvplay.cli", "--profile", str(root),
                           "discovery-state-audit"], capture_output=True, text=True)


def test_cli_without_recordings_and_first_writer(tmp_path):
    profile, one, _ = sample(tmp_path)
    _, two, _ = sample(tmp_path, passive=False)
    first, second = sorted((one, two), key=lambda rec: rec.id, reverse=True)
    for rec in (first, second):
        _index(tmp_path, rec)
    _, unindexed, _ = sample(tmp_path, reward=2, reward_source="visual_proxy")
    import_recording(tmp_path, unindexed.id, "game")
    with closing(profile.connect()) as db:
        row = db.execute(f"SELECT session,ordinal FROM {audit.STATES} WHERE context=?", (ORIGIN,)).fetchone()
        assert row == (first.id, 0)
    (tmp_path / "sessions").rename(tmp_path / "raw-moved-away")
    paths = sorted(path.name for path in tmp_path.iterdir()
                   if path.name not in {"knowledge.sqlite3-shm", "knowledge.sqlite3-wal"})
    before = (tmp_path / "knowledge.sqlite3").read_bytes()
    result = _cli(tmp_path)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["status"] == "structurally_consistent"
    assert report["pinned_sessions"] == 2 and report["unindexed_imports"] == 1
    assert report["keys_with_multiple_sources"] == 2
    assert not any(report["issues"].values())
    assert report["pixels_verified"] is report["repaired"] is False
    # Ordinary SQLite read transactions can set up WAL coordination sidecars.
    assert sorted(path.name for path in tmp_path.iterdir()
                  if path.name not in {"knowledge.sqlite3-shm", "knowledge.sqlite3-wal"}) == paths
    wal = tmp_path / "knowledge.sqlite3-wal"
    assert not wal.exists() or wal.stat().st_size == 0
    assert (tmp_path / "knowledge.sqlite3").read_bytes() == before


def test_partial_missing_wrong_owner_and_corrupt_features(tmp_path):
    profile, rec, green = sample(tmp_path)
    _index(tmp_path, rec)
    stored = (rec.path / green).read_bytes()
    assert query_image(tmp_path, rec.id, stored)["status"] == "exact"
    with closing(profile.connect()) as db, db:
        db.execute(f"DELETE FROM {audit.STATES} WHERE exact=?", (green[:-4],))
        db.execute(f"UPDATE {audit.STATES} SET ordinal=1 WHERE context=?", (ORIGIN,))
    assert query_image(tmp_path, rec.id, stored)["status"] != "exact"
    with closing(profile.connect()) as db, db:
        db.execute(f"UPDATE {audit.STATES} SET b0=-1,rgb=? WHERE context<>?", (b"bad", ORIGIN))
        db.execute("DROP INDEX discovery_state_band0_v1")
        db.execute("DROP INDEX discovery_state_band1_v1")
        db.execute(f"CREATE INDEX discovery_state_band1_v1 ON {audit.STATES}(scope,b1,context) WHERE b1>0")
    report = audit.audit_state_index(tmp_path)
    assert report["status"] == "inconsistent" and report["pinned_sessions"] == 1
    assert report["issues"]["missing_keys"] == report["issues"]["invalid_representatives"] == 1
    assert report["issues"]["malformed_features"] == 1
    assert report["issues"]["missing_band_indexes"] == report["issues"]["malformed_band_indexes"] == 1
    with closing(profile.connect()) as db, db:
        db.execute(f"UPDATE {audit.STATES} SET session=?", ("f" * 32,))
    assert audit.audit_state_index(tmp_path)["issues"]["invalid_representatives"] == 2
    with closing(profile.connect()) as db, db:
        db.execute(f"DROP TABLE {audit.STATES}")
    report = audit.audit_state_index(tmp_path)
    assert report["issues"]["partial_index_schema"] == 1
    assert report["issues"]["missing_keys"] == 3


def test_relabel_stales_pin_even_when_visual_identity_does_not_change(tmp_path):
    profile, rec, _ = sample(tmp_path, reward=1, reward_source="visual_proxy")
    _index(tmp_path, rec)
    with closing(profile.connect()) as db, db:
        raw, = db.execute(f"SELECT evidence FROM {audit.IMPORTS}").fetchone()
        changed = json.loads(raw)
        changed["actions"][0]["reward_source"] = "native"
        db.execute(f"UPDATE {audit.IMPORTS} SET evidence=?", (canonical(changed),))
        db.execute(f"INSERT INTO {audit.RECEIPTS} VALUES (?,?)", ("f" * 32, "a" * 64))
    report = audit.audit_state_index(tmp_path)
    assert report["issues"]["stale_receipts"] == report["issues"]["orphan_receipts"] == 1
    assert report["expected_keys"] == 0 and report["issues"]["unexpected_rows"] == 3
    with closing(profile.connect()) as db:
        assert db.execute(f"SELECT evidence FROM {audit.RECEIPTS} WHERE session=?", (rec.id,)).fetchone() == (
            sha256(raw.encode()).hexdigest(),)


def test_matching_digest_not_enough_for_malformed_body_or_wrong_scope(tmp_path):
    profile, rec, _ = sample(tmp_path)
    _index(tmp_path, rec)
    with closing(profile.connect()) as db, db:
        db.execute(f"UPDATE {audit.STATES} SET scope=? WHERE context=?", ("f" * 64, ORIGIN))
        raw, = db.execute(f"SELECT evidence FROM {audit.IMPORTS}").fetchone()
    report = audit.audit_state_index(tmp_path)
    assert report["issues"]["unexpected_rows"] == report["issues"]["missing_keys"] == 1
    body = json.loads(raw)
    body["actions"][0]["frames"] = []
    bad = canonical(body)
    with closing(profile.connect()) as db, db:
        db.execute(f"UPDATE {audit.IMPORTS} SET evidence=?", (bad,))
        db.execute(f"UPDATE {audit.RECEIPTS} SET evidence=?", (sha256(bad.encode()).hexdigest(),))
    report = audit.audit_state_index(tmp_path)
    assert report["issues"]["malformed_pinned_sources"] == 1 and report["pinned_sessions"] == 0


def test_no_index_no_profile_creation_and_limits_refuse(tmp_path, monkeypatch):
    unused = tmp_path / "does-not-exist"
    failed = _cli(unused)
    assert failed.returncode == 2 and "Cannot audit" in failed.stderr and not unused.exists()
    profile, rec, _ = sample(tmp_path)
    assert audit.audit_state_index(tmp_path)["status"] == "not_indexed"
    import_recording(tmp_path, rec.id, "game")
    report = audit.audit_state_index(tmp_path)
    assert report["unindexed_imports"] == 1 and report["status"] == "not_indexed"
    index_session(tmp_path, rec.id)
    for field, cap, match in (("MAX_INDEX_BYTES", 1, "import budget"),
                              ("MAX_REFERENCES", 1, "reference budget"),
                              ("MAX_STATES", 1, "expected-state budget"),
                              ("MAX_IMPORTS", 0, "receipt budget")):
        with monkeypatch.context() as m:
            m.setattr(audit, field, cap)
            with pytest.raises(ValueError, match=match):
                audit.audit_state_index(tmp_path)
    with closing(profile.connect()) as db, db:
        db.execute(f"DELETE FROM {audit.RECEIPTS}")
    monkeypatch.setattr(audit, "MAX_STATES", 1)
    with pytest.raises(ValueError, match="stored-state budget"):
        audit.audit_state_index(tmp_path)


def test_one_snapshot_when_writer_removes_index_during_audit(tmp_path, monkeypatch):
    profile, rec, _ = sample(tmp_path)
    _index(tmp_path, rec)
    with closing(profile.connect()) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    original_expected = audit._expected
    updates = []

    def competing_writer(raw):
        with closing(profile.connect()) as db, db:
            db.execute(f"DELETE FROM {audit.STATES}")
        updates.append(True)
        return original_expected(raw)

    monkeypatch.setattr(audit, "_expected", competing_writer)
    first = audit.audit_state_index(tmp_path)
    assert updates == [True] and first["status"] == "structurally_consistent"
    monkeypatch.setattr(audit, "_expected", original_expected)
    second = audit.audit_state_index(tmp_path)
    assert second["status"] == "inconsistent" and second["issues"]["missing_keys"] == 3


def test_real_import_with_crop_and_mixed_action(tmp_path):
    from PIL import Image

    from cvplay.actions import ActionCapabilities, ExtendedAction
    from cvplay.core import Observation
    from cvplay.storage import Profile, Recording

    profile = Profile(tmp_path)
    profile.bind_environment("windows")
    rec = Recording(tmp_path)
    geometry = [5, 6, 25, 26]
    caps = ActionCapabilities(("a",), ("click",), ("left",))
    click = ExtendedAction.parse({"kind": "click", "point": [0.2, 0.3], "button": "left"})
    before, after = [rec.frame(Observation.from_image(Image.new("RGB", (20, 20), color)))
                     for color in ("blue", "yellow")]
    rec.event("session_context", environment="windows", mode="explore", capture_region=[0.1, 0.2, 0.9, 0.9])
    rec.event("configuration", mode="hybrid", action_capabilities=caps.describe())
    rec.event("initial_observation", frame=before, geometry=geometry)
    rec.event("action_request", step=0, key=click.key, action=click.to_dict(), before=before, geometry=geometry)
    rec.event("action_result", step=0, after=after, terminal=False, geometry=geometry)
    rec.event("session_end", steps=1, stop="action budget")
    _index(tmp_path, rec)
    result = audit.audit_state_index(tmp_path)
    assert result["status"] == "structurally_consistent"
    assert result["pinned_sessions"] == 1 and result["expected_keys"] == 2


def test_oversized_sqlite_value_does_not_return_partial_cli_result(tmp_path):
    profile, rec, _ = sample(tmp_path)
    _index(tmp_path, rec)
    with closing(profile.connect()) as db, db:
        db.execute(f"UPDATE {audit.IMPORTS} SET evidence=zeroblob(?)", (audit.MAX_IMPORT_BYTES * 2,))
    result = _cli(tmp_path)
    # Either the SQL intake notices an invalid row without materializing its value,
    # or SQLite itself denies it. Neither can report consistent coverage.
    if result.returncode:
        assert result.returncode == 2 and "Cannot audit" in result.stderr and not result.stdout
    else:
        report = json.loads(result.stdout)
        assert report["status"] == "inconsistent"
        assert report["issues"]["invalid_import_rows"] == 1 and report["pinned_sessions"] == 0


@pytest.mark.parametrize("scope_key", ["scope COLLATE NOCASE", "scope DESC"])
def test_band_index_checks_lookup_collation_and_sort_order(tmp_path, scope_key):
    profile, rec, _ = sample(tmp_path)
    _index(tmp_path, rec)
    query = (f"EXPLAIN QUERY PLAN SELECT exact,context,session,ordinal,signature,rgb FROM {audit.STATES} "
             "INDEXED BY discovery_state_band0_v1 WHERE scope=? AND b0=? LIMIT ?")
    with closing(profile.connect()) as db, db:
        params = ("f" * 64, 0, 65)
        assert any("SEARCH" in row[3] for row in db.execute(query, params))
        db.execute("DROP INDEX discovery_state_band0_v1")
        db.execute(f"CREATE INDEX discovery_state_band0_v1 ON {audit.STATES}({scope_key},b0,context)")
        if "NOCASE" in scope_key:
            assert any("SCAN" in row[3] for row in db.execute(query, params))
    report = audit.audit_state_index(tmp_path)
    assert report["status"] == "inconsistent"
    assert report["issues"]["malformed_band_indexes"] == 1
    assert report["issues"]["missing_band_indexes"] == 0


@pytest.mark.parametrize("as_text", [False, True])
def test_bad_present_import_is_not_orphan_and_never_echoes_content(tmp_path, as_text):
    profile, rec, _ = sample(tmp_path)
    _index(tmp_path, rec)
    private = b"private-audit-test-recording\xff"
    with closing(profile.connect()) as db, db:
        value = "CAST(? AS TEXT)" if as_text else "?"
        db.execute(f"UPDATE {audit.IMPORTS} SET evidence={value}", (private,))
    result = _cli(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "private-audit-test-recording" not in result.stderr + result.stdout
    report = json.loads(result.stdout)
    assert report["status"] == "inconsistent"
    assert report["pinned_sessions"] == 0
    assert report["issues"]["invalid_import_rows"] == 1
    assert report["issues"]["orphan_receipts"] == 0


def test_cli_sanitizes_unexpected_sqlite_exception(tmp_path, monkeypatch, capsys):
    import sqlite3

    from cvplay import cli

    def fail(_):
        raise sqlite3.OperationalError("private-audit-test-sqlite-content")

    monkeypatch.setattr(audit, "audit_state_index", fail)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--profile", str(tmp_path), "discovery-state-audit"])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out and "Cannot audit" in captured.err
    assert "private-audit-test-sqlite-content" not in captured.err
