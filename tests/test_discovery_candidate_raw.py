"""Read-only raw route verification through the actual CLI and pinned reader."""
from contextlib import contextmanager
import json
import os
import sqlite3
from pathlib import Path
import subprocess
import sys

import pytest

from cvplay import discovery_candidate_raw as raw
from cvplay import discovery_clip as clip
from cvplay import discovery_route_qualification as fixture
from cvplay.discovery_candidate_route import verify_candidate_raw_recordings

posix_only = pytest.mark.skipif(not clip._SECURE_OPEN, reason="POSIX descriptor-relative opens required")


@pytest.fixture
def frozen(tmp_path):
    root = tmp_path.resolve() / "profile"
    candidate = fixture._train_fixture(root)
    artifact = root / "frozen.json"
    artifact.write_bytes(candidate.data)
    payload = json.loads(candidate.data)
    sources = [pin["session"] for pin in payload["route_receipt"]["sources"]]
    trial = payload["offline_replay"]["trial"]
    return root, candidate, artifact, sources, trial


def verify(frozen, *, profile=None, raw_root=None):
    root, candidate, *_ = frozen
    return verify_candidate_raw_recordings(
        profile if profile is not None else root, candidate.data,
        raw_recordings_root=raw_root if raw_root is not None else root / "sessions",
        expected_digest=candidate.digest, expected_scope_sha256=fixture._SCOPE,
    )


def cli(frozen, *, verify_raw=True, profile=None, raw_root=None):
    root, candidate, artifact, *_ = frozen
    profile = profile if profile is not None else root
    args = [sys.executable, "-B", "-m", "cvplay.discovery_candidate_route", "verify",
            "--profile", str(profile), "--candidate", str(artifact), "--candidate-sha256",
            candidate.digest, "--scope-sha256", fixture._SCOPE]
    if verify_raw:
        args += ["--raw-recordings-root", str(raw_root if raw_root is not None else root / "sessions")]
    return subprocess.run(args, cwd=Path(__file__).resolve().parents[1], text=True,
                          capture_output=True, timeout=15)


def initial(root, session):
    folder = root / "sessions" / session
    log = folder / "events.jsonl"
    row = next(item for item in map(json.loads, log.read_text().splitlines())
               if item["event"] == "initial_observation")
    return folder / row["frame"]


@posix_only
def test_verify_raw_positive_and_no_writes(frozen):
    root, candidate, *_ = frozen
    paths = [p for p in root.rglob("*") if p.is_file()]
    before = {p: p.read_bytes() for p in paths}
    usual = json.loads(cli(frozen, verify_raw=False).stdout)
    report = cli(frozen)
    assert report.returncode == 0, report.stderr
    assert json.loads(report.stdout) == usual | {
        "raw_recording_count": 3, "referenced_png_bytes_verified": True,
        "canonical_log_evidence_matches": True, "original_log_bytes_verified": False,
        "profile_co_location_verified": False, "capture_independence_verified": False,
        "visual_outcome_verified": False,
    }
    assert {p: p.read_bytes() for p in paths} == before
    assert all(not p.exists() or p in before for p in root.rglob("*") if p.is_file()
               and not p.name.endswith(("-shm", "-wal")))
    assert verify(frozen) == (candidate, 3)


@pytest.mark.parametrize("role", ("source", "original_trial"))
@pytest.mark.parametrize("fault", ("missing", "hash_mismatch", "symlink", "fifo"))
@posix_only
def test_verify_raw_refuses_bad_referenced_frame(frozen, tmp_path, role, fault):
    root, _, _, sources, trial = frozen
    victim = initial(root, sources[0] if role == "source" else trial)
    content = victim.read_bytes()
    victim.unlink()
    if fault == "hash_mismatch":
        victim.write_bytes(content + b"\x00")
    elif fault == "symlink":
        outside = tmp_path / "outside.png"
        outside.write_bytes(content)
        victim.symlink_to(outside)
    elif fault == "fifo":
        os.mkfifo(victim)
    assert cli(frozen, verify_raw=False).returncode == 0
    failed = cli(frozen)
    assert failed.returncode == 2 and not failed.stdout
    assert "Traceback" not in failed.stderr and str(victim) not in failed.stderr


@posix_only
def test_verify_raw_rederives_projection_not_whole_log(frozen):
    root, _, _, sources, _ = frozen
    path = root / "sessions" / sources[0] / "events.jsonl"
    data = path.read_bytes()
    path.write_bytes(b"  " + data)
    assert json.loads(cli(frozen).stdout)["original_log_bytes_verified"] is False
    rows = [json.loads(line) for line in data.splitlines()]
    result = next(row for row in rows if row["event"] == "action_result")
    result["reward"], result["reward_source"] = 2, "visual_proxy"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert cli(frozen, verify_raw=False).returncode == 0
    failed = cli(frozen)
    assert failed.returncode == 2 and not failed.stdout


@posix_only
def test_verify_closes_index_snapshot_then_uses_pinned_original_raw_root(frozen, monkeypatch):
    from cvplay import discovery_candidate_route as route

    root, _, _, _, _ = frozen
    pinned = raw.pinned_recordings_root
    snapshot = route._snapshot
    snapshot_closed = False

    @contextmanager
    def track_snapshot(profile):
        nonlocal snapshot_closed
        with snapshot(profile) as db:
            yield db
        snapshot_closed = True
        with pytest.raises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")

    @contextmanager
    def replace_after_open(path):
        assert snapshot_closed
        with pinned(path) as opened:
            (root / "sessions").rename(root / "retained")
            (root / "sessions").mkdir()
            yield opened

    monkeypatch.setattr(route, "_snapshot", track_snapshot)
    monkeypatch.setattr(raw, "pinned_recordings_root", replace_after_open)
    assert verify(frozen)[1] == 3
    assert not list((root / "sessions").iterdir())


@posix_only
def test_verify_uses_explicit_separate_roots_and_refuses_raw_alias(frozen, tmp_path):
    root, _, _, sources, _ = frozen
    index = tmp_path / "trusted-index-only"
    index.mkdir()
    for db_file in root.glob("knowledge.sqlite3*"):
        db_file.rename(index / db_file.name)
    # A has strictly raw recordings; B has strictly indexed SQLite state.
    # Neither can be passed as both selectors; there is no inferred raw path.
    for profile in (root, index):
        failed = cli(frozen, profile=profile, raw_root=profile / "sessions")
        assert failed.returncode == 2 and not failed.stdout
    report = cli(frozen, profile=index, raw_root=root / "sessions")
    assert report.returncode == 0, report.stderr
    body = json.loads(report.stdout)
    assert body["raw_recording_count"] == 3 and not body["profile_co_location_verified"]
    assert cli(frozen, profile=index, verify_raw=False).returncode == 0
    assert "raw_recording_count" not in json.loads(cli(frozen, profile=index, verify_raw=False).stdout)

    for target, tail in ((root, "sessions"), (root / "sessions", "")):
        alias = tmp_path / ("root-alias" if tail else "sessions-alias")
        alias.symlink_to(target, target_is_directory=True)
        failed = cli(frozen, profile=index, raw_root=alias / tail)
        assert failed.returncode == 2 and not failed.stdout and str(target) not in failed.stderr

    victim = initial(root, sources[0])
    victim.write_bytes(victim.read_bytes() + b"\x00")
    failed = cli(frozen, profile=index, raw_root=root / "sessions")
    assert failed.returncode == 2 and not failed.stdout


@pytest.mark.parametrize(("field", "limit"), (
    ("MAX_RAW_BYTES", 500), ("MAX_RAW_PIXELS", 500), ("MAX_RAW_EVENTS", 2),
    ("MAX_RAW_REFS", 2),  # initial/before share one PNG but still cost references
))
@posix_only
def test_verify_raw_enforces_aggregate_work_limits(frozen, monkeypatch, field, limit):
    monkeypatch.setattr(raw, field, limit)
    with pytest.raises(ValueError, match="aggregate verification budget"):
        verify(frozen)


@posix_only
def test_verify_raw_budget_is_shared_across_recordings(frozen, monkeypatch):
    root, _, _, sources, trial = frozen
    sizes = [sum(p.stat().st_size for p in (root / "sessions" / name).iterdir())
             for name in (*sources, trial)]
    # Each session fits alone; two complete sessions cannot fit together.
    assert max(sizes) < sum(sorted(sizes)[:2])
    monkeypatch.setattr(raw, "MAX_RAW_BYTES", max(sizes))
    with pytest.raises(ValueError, match="aggregate verification budget"):
        verify(frozen)


def test_verify_raw_unsupported_platform_refuses_before_raw_open(frozen, monkeypatch):
    if not clip._SECURE_OPEN:
        assert cli(frozen, verify_raw=False).returncode == 0
        assert cli(frozen).returncode == 2  # actual Windows/unsupported CLI path
    monkeypatch.setattr(clip, "_SECURE_OPEN", False)
    with pytest.raises(ValueError, match="directory-relative"):
        verify(frozen)
