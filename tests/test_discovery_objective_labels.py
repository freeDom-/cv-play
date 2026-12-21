from contextlib import closing
from hashlib import sha256
import json
import subprocess
import sys

import pytest

from cvplay.discovery_mechanics import inspect_mechanics
from cvplay.discovery_evidence import import_recording
from cvplay.discovery_states import index_session
from cvplay.discovery_objective_labels import MAX_LABEL_BYTES
from test_discovery_evidence import sample


def _run(*args, audited=False):
    if audited:
        bootstrap = """import runpy, sys
def deny(name, args):
    if name.startswith('socket.'):
        raise AssertionError('Socket activity is forbidden for offline objective labels')
sys.addaudithook(deny)
runpy.run_module('cvplay.discovery_mechanics', run_name='__main__')
"""
        entry = ["-c", bootstrap]
    else:
        entry = ["-m"]
    return subprocess.run([sys.executable, "-B", *entry, *map(str, args)],
                          capture_output=True, encoding="utf-8", timeout=60, check=False)


def _output(run):
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def _manifest(targets, status="reached"):
    return dict(schema_version=1, scope_sha256=targets["scope_sha256"], labels=[
        dict(target=targets["targets"][0], objective="move-visible", status=status)])


def test_cli_attach_operator_goals_to_indexed_recordings(tmp_path):
    root = tmp_path / "profile"
    _, explore, _ = sample(root)
    _, learn, _ = sample(root, mode="learn", reward=7, reward_source="visual_proxy")
    scope_pins = set()
    for rec in (explore, learn):
        args = ("cvplay.cli", "--profile", root)
        assert _output(_run(*args, "discovery-import", rec.id, "--game", "roguelike"))["status"] == "imported"
        scope_pins.add(_output(_run(*args, "discovery-state-index", rec.id))["scope"])
    args = ("--profile", root, "--sessions", explore.id, learn.id)
    snapshot = {p: p.read_bytes() for p in (root / "knowledge.sqlite3", *root.glob("sessions/*/*"))}
    baseline = _output(_run(*args, audited=True))
    result = _output(_run(*args, "--objective-label-targets", audited=True))
    available = result.pop("operator_objective_targets")
    assert result == baseline
    assert {available["scope_sha256"]} == scope_pins
    assert len(available["targets"]) == 4
    first, second = sorted((t for t in available["targets"] if t["session"] == explore.id),
                           key=lambda t: t["observation"])
    assert (first["role"], second["role"], first["observation"], second["observation"]) == ("result", "passive", 1, 2)
    assert first["evidence_sha256"] == baseline["sources"][explore.id]
    # The passive frame repeats the before pixels, not the before context.
    before, context = baseline["hypotheses"][0]["frame"], baseline["hypotheses"][0]["history"]
    assert second["state"].split(":")[0] == before
    assert second["state"].split(":")[1] != context
    third = next(t for t in available["targets"] if t["session"] == learn.id)
    manifest = _manifest(available)
    manifest["labels"] = [dict(target=t, objective="move-visible", status=status)
                          for t, status in [(first, "reached"), (second, "not_reached"), (third, "unknown")]]
    manifest_path = tmp_path / "labels.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    report = _output(_run(*args, "--objective-labels", manifest_path, audited=True))
    annotation = report.pop("operator_objectives")
    assert annotation["source"] == "operator_annotation" and annotation["objective_verified"] is False
    assert sorted(annotation["labels"], key=lambda x: (x["target"]["session"], x["target"]["observation"])) == sorted(
        manifest["labels"], key=lambda x: (x["target"]["session"], x["target"]["observation"]))
    assert len(annotation["labels"]) == 3  # Missing fourth label is not false/unknown.
    assert report == baseline  # No effect on outcomes, terminal, evidence counts or reward provenance.
    rows = [r for h in report["hypotheses"] for o in h["outcomes"] for r in o["observations"]]
    assert {(r["reward_source"], r["reward"], r["recorded_terminal"]) for r in rows} == {
        ("unknown", None, False), ("visual_proxy", 7, False)}
    assert not report["reward_inferred"] and not report["promotion"]
    assert {p: p.read_bytes() for p in snapshot} == snapshot


@pytest.fixture
def indexed(tmp_path):
    profile, rec, _ = sample(tmp_path)
    import_recording(profile.root, rec.id, "roguelike")
    index_session(profile.root, rec.id)
    targets = inspect_mechanics(profile.root, [rec.id], objective_label_targets=True)["operator_objective_targets"]
    return profile, rec.id, targets


@pytest.mark.parametrize(("field", "value"), [
    ("session", "f" * 32),
    ("evidence_sha256", "0" * 64),
    ("step", 8),
    ("observation", 5),
    ("state", "0" * 64 + ":" + "f" * 64),
    ("role", "initial"),
])
def test_refuse_mismatched_target_even_with_correct_scope(indexed, field, value):
    profile, ident, targets = indexed
    manifest = _manifest(targets)
    manifest["labels"][0]["target"][field] = value
    with pytest.raises(ValueError, match="objective .*label|objective target"):
        inspect_mechanics(profile.root, [ident], objective_labels=manifest)


@pytest.mark.parametrize(("field", "value"), [
    ("status", True), ("status", "success"), ("objective", "unbounded operator prose!"),
])
def test_refuse_unstructured_objectives(indexed, field, value):
    profile, ident, targets = indexed
    manifest = _manifest(targets)
    manifest["labels"][0][field] = value
    with pytest.raises(ValueError, match="Invalid operator objective label"):
        inspect_mechanics(profile.root, [ident], objective_labels=manifest)


def test_refuse_duplicate_labels_and_foreign_scope(indexed):
    profile, ident, targets = indexed
    manifest = _manifest(targets)
    manifest["labels"].append(dict(manifest["labels"][0], status="not_reached"))
    with pytest.raises(ValueError, match="Duplicate or contradictory"):
        inspect_mechanics(profile.root, [ident], objective_labels=manifest)
    manifest = _manifest(targets)
    manifest["scope_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="mismatched operator objective manifest"):
        inspect_mechanics(profile.root, [ident], objective_labels=manifest)


def test_refuse_same_frame_with_wrong_context_and_excess_labels(indexed):
    profile, ident, targets = indexed
    manifest = _manifest(targets)
    target = manifest["labels"][0]["target"]
    target["state"] = target["state"].split(":")[0] + ":" + "f" * 64
    with pytest.raises(ValueError, match="target does not match"):
        inspect_mechanics(profile.root, [ident], objective_labels=manifest)
    manifest = _manifest(targets)
    manifest["labels"] *= 257
    with pytest.raises(ValueError, match="mismatched operator objective manifest"):
        inspect_mechanics(profile.root, [ident], objective_labels=manifest)


def test_refuse_stale_receipt_and_model_mode(indexed):
    profile, ident, targets = indexed
    manifest = _manifest(targets)
    with closing(profile.connect()) as db, db:
        raw = db.execute("SELECT evidence FROM discovery_recordings_v1 WHERE session=?", (ident,)).fetchone()[0]
        body = json.loads(raw)
        body["mode"] = "model"
        changed = json.dumps(body)
        db.execute("UPDATE discovery_recordings_v1 SET evidence=? WHERE session=?", (changed, ident))
    with pytest.raises(ValueError, match="not indexed"):
        inspect_mechanics(profile.root, [ident], objective_labels=manifest)
    with closing(profile.connect()) as db, db:
        db.execute("UPDATE discovery_state_session_v1 SET evidence=? WHERE session=?",
                   (sha256(changed.encode()).hexdigest(), ident))
    with pytest.raises(ValueError, match="indexed native Explore or Learn"):
        inspect_mechanics(profile.root, [ident], objective_label_targets=True)


@pytest.mark.parametrize("data", [b" ", b'{"a": 1, "a": 2}', b'{"a":NaN}', b"[" * 1500,
                                  b" " * (MAX_LABEL_BYTES + 1), b"\xff", b"null"])
def test_cli_refuses_invalid_manifest_without_partial_report(indexed, tmp_path, data):
    profile, ident, _ = indexed
    path = tmp_path / "private-label-filename.json"
    path.write_bytes(data)
    run = _run("--profile", profile.root, "--sessions", ident, "--objective-labels", path, audited=True)
    assert run.returncode == 2 and run.stdout == ""
    assert "private-label-filename" not in run.stderr
