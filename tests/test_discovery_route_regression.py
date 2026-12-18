from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
import sqlite3
import subprocess
import sys

from PIL import Image, ImageDraw, PngImagePlugin
import pytest

from cvplay import discovery_route_holdout as holdout, discovery_route_regression as regression
from cvplay.actions import ActionCapabilities
from cvplay.core import Observation
from cvplay.discovery_candidate_route import compile_candidate_route
from cvplay.discovery_evidence import import_recording
from cvplay.discovery_route_receipts import make_route_receipt
from cvplay.discovery_states import ORIGIN, _hash, index_session
from cvplay.storage import Profile, Recording, canonical

CAPS = ActionCapabilities(("a", "b"))
GEOMETRY = [2, 3, 42, 43]
ACTION = dict(kind="tap", key="a")


def _png(color):
    canvas = Image.new("RGB", (40, 40), "#101010")
    ImageDraw.Draw(canvas).rectangle((5, 6, 25, 30), fill=color)
    return Observation.from_image(canvas)


A, B, C, D, E, F, G = map(_png, ("red", "green", "orange", "blue", "purple", "brown", "yellow"))


def _append(root, clock, frames=(B,), *, key="a", start=A, game="probe", index=True, extra=False):
    rec = Recording(root)

    def event(name, **kwargs):
        nonlocal clock
        clock += .1
        rec.event(name, elapsed=clock, **kwargs)

    def action(ordinal, before, outputs, button):
        event("action_request", step=ordinal, key=button, action=dict(kind="tap", key=button),
              before=rec.frame(before), geometry=GEOMETRY)
        event("action_result", step=ordinal, after=rec.frame(outputs[0]), terminal=False,
              reward=None, geometry=GEOMETRY)
        for frame in outputs[1:]:
            event("temporal_sample", step=ordinal, frame=rec.frame(frame), geometry=GEOMETRY)

    event("session_context", environment="linux-x11", mode="explore")
    event("configuration", mode="hybrid", action_capabilities=CAPS.describe())
    event("initial_observation", frame=rec.frame(start), geometry=GEOMETRY)
    action(0, start, frames, key)
    if extra:
        action(1, frames[-1], (F,), key)
    event("session_end", steps=int(extra) + 1, stop="action budget", terminal=False)
    assert import_recording(root, rec.id, game)["status"] == "imported"
    if index:
        evidence = index_session(root, rec.id)
        assert evidence["status"] == "indexed"
        assert index_session(root, rec.id)["evidence_sha256"] == evidence["evidence_sha256"]
        digest = evidence["evidence_sha256"]
    else:
        with closing(sqlite3.connect(root / "knowledge.sqlite3")) as db:
            raw, = db.execute("SELECT evidence FROM discovery_recordings_v1 WHERE session=?",
                              (rec.id,)).fetchone()
        digest = sha256(raw.encode()).hexdigest()
    return dict(session=rec.id, evidence_sha256=digest)


@pytest.fixture
def frozen(tmp_path):
    Profile(tmp_path).bind_environment("linux-x11")
    s1, s2 = _append(tmp_path, 1), _append(tmp_path, 2)
    original = _append(tmp_path, 3, (C, B))
    start = f"{A.digest}:{ORIGIN}"
    goal = f'{B.digest}:' + _hash([[A.digest, ACTION]])
    receipt = make_route_receipt(tmp_path, [s1["session"], s2["session"]], start, goal)
    scope = json.loads(receipt.data)["discovery_scope_sha256"]
    candidate = compile_candidate_route(tmp_path, receipt.data,
                                       receipt_sha256=receipt.digest,
                                       expected_scope_sha256=scope, trial=original["session"])
    return s1, original, candidate, scope


def _manifest(trials):
    return json.dumps(dict(schema_version=1, trials=trials), indent=2).encode()


def _check(tmp_path, frozen, trials):
    _, _, candidate, scope = frozen
    cohort = _manifest(trials)
    return regression.check_route_regression(tmp_path, candidate.data, cohort,
                                             candidate_sha256=candidate.digest, scope_sha256=scope,
                                             cohort_sha256=sha256(cohort).hexdigest())


def test_actual_cli_reports_byte_comparisons_unknown_and_unavailable(tmp_path, frozen):
    source, original, candidate, scope = frozen
    fresh = _append(tmp_path, 4, (D, B))
    alias = _append(tmp_path, 5, (C, B, B), extra=True)
    missed = _append(tmp_path, 6, (E,))
    other_action = _append(tmp_path, 7, (F, B), key="b")
    missing_index = _append(tmp_path, 8, (G, B), index=False)
    wrong_scope = _append(tmp_path, 9, (B,), game="other")
    cohort = _manifest([source, original, fresh, alias, missed, other_action, missing_index, wrong_scope])
    before = (tmp_path / "knowledge.sqlite3").read_bytes()
    result = _cohort_cli(tmp_path, candidate, scope, cohort)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["counts"] == dict(unknown=3, unavailable=5)
    assert report["png_byte_counts"] == dict(matched=1, recorded_mismatch=1)
    assert [row["png_byte_comparison"] for row in report["trials"]] == [
        None, None, "matched", None, "recorded_mismatch", None, None, None]
    assert [(row["status"], row["reason"]) for row in report["trials"]] == [
        ("unavailable", "pinned_source_or_original_trial"),
        ("unavailable", "pinned_source_or_original_trial"),
        ("unknown", "decoded_pixels_not_verified"),
        ("unavailable", "reused_png_byte_trace"),
        ("unknown", "decoded_pixels_not_verified"),
        ("unknown", "unexpected_action"),
        ("unavailable", "not_indexed"),
        ("unavailable", "scope_mismatch")]
    assert report["candidate_evidence_matches"] and report["selection"] == "operator_selected"
    assert not any(report[k] for k in ("promotion", "approved_for_play", "executable",
        "decoded_pixels_verified", "capture_independence_verified", "chronology_verified", "verified_delivery"))
    assert (tmp_path / "knowledge.sqlite3").read_bytes() == before and not result.stderr


def test_rejects_both_clock_only_cohort_clones_in_either_order(tmp_path, frozen):
    first = _append(tmp_path, 4, (D, B))
    clone = _append(tmp_path, 5, (D, B, B), extra=True)
    useful = _append(tmp_path, 6, (E, B))
    for trials in ([first, clone, useful], [useful, clone, first]):
        report = _check(tmp_path, frozen, trials)
        by_id = {row["session"]: row["reason"] for row in report["trials"]}
        assert by_id == {first["session"]: "reused_png_byte_trace", clone["session"]: "reused_png_byte_trace",
                         useful["session"]: "decoded_pixels_not_verified"}
        assert report["counts"] == dict(unknown=1, unavailable=2)
        assert report["png_byte_counts"] == dict(matched=1, recorded_mismatch=0)


def test_same_original_pixels_rearranged_or_only_postgoal_is_unavailable(tmp_path, frozen):
    moved = _append(tmp_path, 4, (B, C, B, A, B))
    after_goal_only = _append(tmp_path, 5, (B,), extra=True)
    report = _check(tmp_path, frozen, [moved, after_goal_only])
    assert report["counts"]["unavailable"] == 2 and report["png_byte_counts"]["matched"] == 0


def test_unexpected_start_is_unknown_and_changed_or_missing_pins_unavailable(tmp_path, frozen):
    outside = _append(tmp_path, 4, (D, B), start=E)
    shifted = _append(tmp_path, 5, (F, B))
    manifest = [outside, dict(shifted, evidence_sha256="f" * 64),
                dict(session="0" * 32, evidence_sha256="e" * 64)]
    report = _check(tmp_path, frozen, manifest)
    assert [(entry["status"], entry["reason"]) for entry in report["trials"]] == [
        ("unknown", "unexpected_start"), ("unavailable", "evidence_pin_changed"),
        ("unavailable", "missing_or_invalid_evidence")]


def test_cohort_validation_fails_closed_before_opening_profile(frozen):
    source, original, candidate, scope = frozen
    bad = [b"", b"{" * 4097, _manifest([]), _manifest([source] * 9),
           _manifest([source, source]), _manifest([source, dict(original, evidence_sha256=source["evidence_sha256"])]),
           _manifest([dict(source, evidence_sha256="invalid")]),
           b'{"schema_version":1,"schema_version":1,"trials":[]}', b"\xff"]
    for raw in bad:
        with pytest.raises(ValueError):
            regression.check_route_regression("no-database", candidate.data, raw,
                candidate_sha256=candidate.digest, scope_sha256=scope, cohort_sha256=sha256(raw).hexdigest())
    with pytest.raises(ValueError, match="pinned SHA-256"):
        regression.check_route_regression("no-database", candidate.data, _manifest([source]),
            candidate_sha256=candidate.digest, scope_sha256=scope, cohort_sha256="f"*64)


def test_changed_snapshot_on_original_blocks_all_trials(tmp_path, frozen):
    _, original, _, _ = frozen
    fresh = _append(tmp_path, 4, (D, B))
    with closing(sqlite3.connect(tmp_path / "knowledge.sqlite3")) as db, db:
        db.execute("DELETE FROM discovery_state_session_v1 WHERE session=?", (original["session"],))
    with pytest.raises(ValueError, match="Held-out recording is not indexed"):
        _check(tmp_path, frozen, [fresh])


def test_candidate_and_trial_use_same_wal_read_snapshot(tmp_path, frozen, monkeypatch):
    fresh = _append(tmp_path, 4, (D, B))
    path = tmp_path / "knowledge.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA journal_mode=wal").fetchone() == ("wal",)
    original = regression._verify_candidate_in_snapshot
    trace = []

    def competing(db, *args):
        db.set_trace_callback(trace.append)
        verified = original(db, *args)
        with closing(sqlite3.connect(path)) as writer, writer:
            writer.execute("DELETE FROM discovery_state_session_v1 WHERE session=?", (fresh["session"],))
        return verified

    monkeypatch.setattr(regression, "_verify_candidate_in_snapshot", competing)
    assert _check(tmp_path, frozen, [fresh])["png_byte_counts"]["matched"] == 1
    assert any("discovery_recordings_v1" in line and fresh["session"] in line for line in trace)
    assert _check(tmp_path, frozen, [fresh])["trials"][0]["reason"] == "not_indexed"


def _cohort_cli(tmp_path, candidate, scope, cohort):
    (tmp_path / "cohort.json").write_bytes(cohort)
    (tmp_path / "candidate.json").write_bytes(candidate.data)
    return subprocess.run([sys.executable, "-m", "cvplay.discovery_route_regression",
        "--profile", str(tmp_path), "--candidate", str(tmp_path / "candidate.json"),
        "--candidate-sha256", candidate.digest, "--scope-sha256", scope,
        "--cohort", str(tmp_path / "cohort.json"), "--cohort-sha256", sha256(cohort).hexdigest()],
        capture_output=True)


def test_corrupt_text_cli_never_echoes_sqlite_or_evidence(tmp_path, frozen):
    _, _, candidate, scope = frozen
    fresh = _append(tmp_path, 4, (D, B))
    with closing(sqlite3.connect(tmp_path / "knowledge.sqlite3")) as db, db:
        db.execute("UPDATE discovery_recordings_v1 SET evidence=CAST(? AS TEXT) WHERE session=?",
                   (b"secret-test-value\xff", fresh["session"]))
    result = _cohort_cli(tmp_path, candidate, scope, _manifest([fresh]))
    assert result.returncode == 2 and not result.stdout
    assert b"secret-test-value" not in result.stderr and b"Traceback" not in result.stderr


def test_overflow_is_per_trial_without_runtime_traceback(tmp_path, frozen):
    _, _, candidate, scope = frozen
    malformed = _append(tmp_path, 4, (D, B))
    good = _append(tmp_path, 5, (E, B))
    with closing(sqlite3.connect(tmp_path / "knowledge.sqlite3")) as db, db:
        raw, = db.execute("SELECT evidence FROM discovery_recordings_v1 WHERE session=?",
                          (malformed["session"],)).fetchone()
        body = json.loads(raw)
        body["scope"]["capture_region"] = [10 ** 390, 0, 1, 1]
        body["test_private_value"] = "private-overflow-value"
        corrupt = canonical(body)
        malformed["evidence_sha256"] = sha256(corrupt.encode()).hexdigest()
        db.execute("UPDATE discovery_recordings_v1 SET evidence=?,evidence_bytes=? WHERE session=?",
                   (corrupt, len(corrupt.encode()), malformed["session"]))
        db.execute("UPDATE discovery_state_session_v1 SET evidence=? WHERE session=?",
                   (malformed["evidence_sha256"], malformed["session"]))
    before = (tmp_path / "knowledge.sqlite3").read_bytes()
    result = _cohort_cli(tmp_path, candidate, scope, _manifest([malformed, good]))
    assert result.returncode == 0 and not result.stderr
    report = json.loads(result.stdout)
    assert b"private-overflow-value" not in result.stdout
    assert report["trials"][0]["reason"] == "invalid_evidence"
    assert report["trials"][1]["png_byte_comparison"] == "matched"
    assert report["counts"] == dict(unknown=1, unavailable=1)
    assert (tmp_path / "knowledge.sqlite3").read_bytes() == before


def test_metadata_only_clone_cannot_claim_a_new_visual_match(tmp_path, frozen):
    _, _, candidate, scope = frozen
    clone_bytes = BytesIO()
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Comment", "same decoded pixels")
    with Image.open(BytesIO(C.png)) as frame:
        frame.save(clone_bytes, format="PNG", pnginfo=metadata)
        with Image.open(BytesIO(clone_bytes.getvalue())) as clone:
            assert clone.mode == frame.mode and clone.size == frame.size
            assert clone.tobytes() == frame.tobytes()
    clone = Observation(clone_bytes.getvalue(), 0)
    assert clone.digest != C.digest
    trial = _append(tmp_path, 4, (clone, B))
    result = _cohort_cli(tmp_path, candidate, scope, _manifest([trial]))
    assert result.returncode == 0 and not result.stderr
    report = json.loads(result.stdout)
    assert not report["decoded_pixels_verified"]
    assert report["counts"] == dict(unknown=1, unavailable=0)
    assert report["png_byte_counts"] == dict(matched=1, recorded_mismatch=0)
    assert report["trials"][0]["status"] == "unknown"
    assert report["trials"][0]["reason"] == "decoded_pixels_not_verified"


def test_candidate_cli_sanitizes_corrupt_indexed_source(tmp_path, frozen):
    source, _, candidate, scope = frozen
    with closing(sqlite3.connect(tmp_path / "knowledge.sqlite3")) as db, db:
        db.execute("UPDATE discovery_recordings_v1 SET evidence=CAST(? AS TEXT) WHERE session=?",
                   (b"secret-test-value\xff", source["session"]))
    (tmp_path / "candidate.json").write_bytes(candidate.data)
    result = subprocess.run([sys.executable, "-m", "cvplay.discovery_candidate_route",
        "verify", "--profile", str(tmp_path), "--candidate", str(tmp_path / "candidate.json"),
        "--candidate-sha256", candidate.digest, "--scope-sha256", scope],
        capture_output=True)
    assert result.returncode == 2 and not result.stdout
    assert b"secret-test-value" not in result.stderr and b"Traceback" not in result.stderr


def test_copy_postgoal_and_refused_action_cannot_poison_other_cohort_trial(tmp_path, frozen):
    useful = _append(tmp_path, 4, (F, B))
    # F occurs only after this copy has already reached the pinned goal.
    padded_source = _append(tmp_path, 5, (B,), extra=True)
    # This other trace shows F within its first action, but never attempts
    # the candidate's planned key, so none of its footage is comparable.
    off_policy = _append(tmp_path, 6, (F, B), key="b")
    for trials in ([useful, padded_source, off_policy], [off_policy, padded_source, useful]):
        report = _check(tmp_path, frozen, trials)
        by_id = {row["session"]: row for row in report["trials"]}
        assert by_id[useful["session"]]["png_byte_comparison"] == "matched"
        assert by_id[padded_source["session"]]["reason"] == "reused_png_byte_trace"
        assert by_id[off_policy["session"]]["reason"] == "unexpected_action"
        assert report["png_byte_counts"] == dict(matched=1, recorded_mismatch=0)


@pytest.mark.parametrize("role", ["cohort", "original", "source"])
def test_corrupt_large_marker_never_leaves_sqlite(tmp_path, frozen, monkeypatch, role):
    source, original, candidate, scope = frozen
    good = _append(tmp_path, 4, (D, B))
    bad = _append(tmp_path, 5, (E, B))
    target = {"cohort": bad, "original": original, "source": source}[role]
    with closing(sqlite3.connect(tmp_path / "knowledge.sqlite3")) as db, db:
        db.execute("UPDATE discovery_state_session_v1 SET evidence=zeroblob(8388608) WHERE session=?",
                   (target["session"],))
        assert db.execute("SELECT typeof(evidence),length(evidence) FROM discovery_state_session_v1 "
                          "WHERE session=?", (target["session"],)).fetchone() == ("blob", 8388608)

    # Guard the actual SQLite/Python boundary, not the size of the final report.
    # Completed fixtures contain small text evidence; no stored marker should
    # ever be returned, especially not the oversized corrupt value.
    original_connect = holdout._connect
    observed_selects = []

    def recording_factory(cursor, row):
        assert not any(isinstance(v, bytes) for v in row)
        observed_selects.append(tuple(d[0] for d in cursor.description))
        assert observed_selects[-1] != ("evidence",)
        return row

    def connector(root):
        db = original_connect(root)
        db.row_factory = recording_factory
        return db

    monkeypatch.setattr(holdout, "_connect", connector)
    if role == "cohort":
        result = _check(tmp_path, frozen, [bad, good])
        assert result["trials"][0]["reason"] == "not_indexed"
        assert result["trials"][1]["png_byte_comparison"] == "matched"
        cli = _cohort_cli(tmp_path, candidate, scope, _manifest([bad, good]))
        assert cli.returncode == 0 and not cli.stderr
        assert json.loads(cli.stdout) == result
    else:
        with pytest.raises(ValueError, match="not indexed on its current evidence"):
            _check(tmp_path, frozen, [good])
    assert observed_selects
