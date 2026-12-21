from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import subprocess
import sys
import time

import PIL
from PIL import Image
import pytest

from cvplay import frozen_mixed_play as frozen
from cvplay.core import Observation
from cvplay.hybrid import DispatchInterrupted
from cvplay.live_learning import LearningLedger
from cvplay.moving import MovingPuzzle
from cvplay.storage import Profile, Recording, canonical


OFFLINE = """import sys
def deny(event, _):
    if event.startswith("socket."):
        raise AssertionError("offline test forbids socket activity")
sys.addaudithook(deny)
from cvplay.cli import main
main()
"""
PLAY_SEEDS = (731240100, 731240101, 731240102, 731240103)
SOURCE = Path(__file__).resolve().parents[1]


def _cmd(cwd, *args, error=None):
    env = dict(os.environ, PYTHONPATH=str(SOURCE), PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, "-c", OFFLINE, *map(str, args)], cwd=cwd,
                            env=env, capture_output=True, text=True, timeout=30)
    if error is not None:
        assert not result.stdout  # A failed export must never report a pin.
        assert result.returncode == 2 and error in result.stderr, result.stderr
        return None
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    home = tmp_path_factory.mktemp("moving-fit")
    directory = home / "profile"
    for count, budget in ((2, 48), (4, 64)):
        _cmd(home, "--profile", directory, "learn-live-offline", "--game", "moving",
             "--variant", "mixed-v2", "--authorize", "--authorize-learning",
             "--seconds", "10", "--episodes", count, "--max-actions", budget)
    ledger = LearningLedger(Profile(directory), "moving", frozen.CAPS, variant="mixed-v2", read_only=True)
    rows, summary = ledger.snapshot()
    assert summary["trials"] == 17 and {r[-1] for r in rows} == set(range(320000000, 320000006))
    before = ledger.training_frames()
    db = directory / "knowledge.sqlite3"
    baseline = sha256(db.read_bytes()).hexdigest()
    existing = {p.name for p in directory.iterdir()}
    assert not any(name.endswith(("-wal", "-shm", "-journal")) for name in existing)
    pin = home / "snapshot.json"
    report = _cmd(home, "--profile", directory, "freeze-moving-offline", "--output", pin)
    assert report == dict(bytes=len(pin.read_bytes()), sha256=sha256(pin.read_bytes()).hexdigest(), approval=False)
    assert sha256(db.read_bytes()).hexdigest() == baseline
    assert {p.name for p in directory.iterdir()} == existing
    assert json.loads(pin.read_bytes())["rows"] == [list(r) for r in rows]
    _cmd(home, "--profile", directory, "freeze-moving-offline", "--output", pin, error="exists")
    directory.rename(home / "retained-source")
    return pin, report["sha256"], before


def test_fresh_frozen_cli_plays_owned_fixture_without_a_profile_or_model(trained, tmp_path):
    artifact, digest, (train_initial, train_before) = trained
    expected_goal = Observation.from_image(Image.new("RGB", (320, 240), (24, 48, 80))).digest
    for seed in PLAY_SEEDS:
        result = _cmd(tmp_path, "play-moving-frozen-offline", "--snapshot", artifact,
                      "--expected-sha256", digest, "--authorize", "--seed", seed)
        assert result["snapshot_sha256"] == digest and result["game"] == "moving"
        assert result["actions"] == result["local_actions"] == 2
        assert result["terminal"] and result["reward"] == 2
        assert result["reasoning_requests"] == result["reasoning_actions"] == result["http_requests"] == 0
        assert not result["network_authorized"] and not result["native_desktop"] and not result["promotion"]
        assert result["reward_authority"] == "trusted_offline_simulator"
        assert result["learning"]["frozen"] and result["learning"]["staged_trials"] == 0
        assert result["initial_frame"] not in train_initial and not result["recording_retained"]
        trace = result["trace"]
        assert [r["kind"] for r in trace] == ["click", "drag"]
        assert all(r["before"] not in train_before for r in trace)
        assert trace[-1]["after"] == expected_goal
    assert sha256(artifact.read_bytes()).hexdigest() == digest and not list(tmp_path.iterdir())


@pytest.mark.parametrize("without_uname", [False, True], ids=("native_metadata", "without_uname"))
def test_benchmark_uses_real_frozen_play_with_disjoint_stage_metrics(trained, tmp_path, without_uname):
    artifact, digest, _ = trained
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(SOURCE), os.environ.get("PYTHONPATH", ""))),
               PYTHONDONTWRITEBYTECODE="1")
    script = OFFLINE.replace("from cvplay.cli import main", "from cvplay.frozen_moving_benchmark import main")
    if without_uname:
        # Windows has no os.uname. Exercise that branch under the same strict
        # socket audit on every CI host, not only on the Windows runners.
        script = script.replace(
            "\nmain()", "\nimport importlib, os, platform\n"
            "if hasattr(os, 'uname'):\n    del os.uname\n"
            "importlib.reload(platform)  # Do not let an earlier uname cache hide a lookup.\nmain()"
        )
    result = subprocess.run(
        [sys.executable, "-c", script, "--snapshot", str(artifact), "--expected-sha256", digest,
         "--rounds", "1", "--authorize"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["snapshot_sha256"] == digest
    assert report["positive_terminal_runs"] == 4 and len(report["runs"]) == 4
    assert report["model_requests"] == report["http_requests"] == 0
    assert not report["native_desktop"]
    assert report["reward_authority"] == "trusted_offline_simulator"
    machine = os.uname().machine if not without_uname and hasattr(os, "uname") else None
    assert report["runtime"] == dict(system=sys.platform, machine=machine,
                                     pointer_bits=struct.calcsize("P") * 8,
                                     python=sys.version.split()[0], pillow=PIL.__version__)
    counts = {name: row["samples"] for name, row in report["timing_ms"].items()}
    assert counts == dict(capture=8, local_decision=8, recapture=8, dispatch=8, post_capture=8,
                          completed_tick=8, full_play_call=4)
    for row in report["timing_ms"].values():
        assert 0 <= row["p50"] <= row["p95"] <= row["maximum"]
    assert sha256(artifact.read_bytes()).hexdigest() == digest and not list(tmp_path.iterdir())

    # Each complete actual tick contains its own decision and all four adapter
    # spans, without adding one stage to another in the timing output.
    from cvplay.frozen_moving_benchmark import SEEDS
    row = frozen.play(artifact, digest, authorize=True, seed=SEEDS[0], _measure_latency=True)
    samples = row["latency_samples_ms"]
    actual = [samples[k] for k in ("capture", "local_decision", "recapture", "dispatch", "post_capture")]
    for total, *parts in zip(samples["completed_tick"], *actual, strict=True):
        assert total >= sum(parts)

    # The instrumentation is absent from the ordinary report.
    ordinary = frozen.play(artifact, digest, authorize=True, seed=SEEDS[0])
    assert ordinary["trace"] == row["trace"]
    assert "latency_samples_ms" not in ordinary
    assert "local_decision" not in ordinary["session_telemetry"]["timings_ms"]


def test_benchmark_reports_abstention_without_inventing_dispatch_samples(trained, tmp_path):
    from cvplay.frozen_moving_benchmark import benchmark, MAX_ROUNDS
    artifact, digest, _ = trained
    with pytest.raises(ValueError, match="authorization"):
        benchmark(artifact, digest)
    with pytest.raises(ValueError, match="Rounds"):
        benchmark(artifact, digest, authorize=True, rounds=MAX_ROUNDS+1)
    scope = json.loads(artifact.read_bytes())
    scope["rows"] = [row for row in scope["rows"] if json.loads(row[0])["previous_positive"] == "click"]
    incomplete = tmp_path / "partial.json"
    incomplete.write_bytes(canonical(scope).encode())
    pin = sha256(incomplete.read_bytes()).hexdigest()
    report = benchmark(incomplete, pin, rounds=1, authorize=True)
    assert report["positive_terminal_runs"] == 0
    assert all(r["actions"] == 0 and not r["terminal"] and r["stop"] == "no qualified mixed rule"
               for r in report["runs"])
    for stage in ("capture", "local_decision", "full_play_call"):
        assert report["timing_ms"][stage]["samples"] == 4
    for stage in ("recapture", "dispatch", "post_capture", "completed_tick"):
        assert report["timing_ms"][stage] == dict(samples=0, p50=None, p95=None, maximum=None)


def test_independent_authorization_and_unknown_before_input(trained, tmp_path):
    artifact, digest, _ = trained
    _cmd(tmp_path, "play-moving-frozen-offline", "--snapshot", artifact, "--expected-sha256", digest,
         error="--authorize")
    _cmd(tmp_path, "--profile", tmp_path/"unwanted", "play-moving-frozen-offline", "--snapshot", artifact,
         "--expected-sha256", digest, "--authorize", error="not a profile")
    scope = json.loads(artifact.read_bytes())
    # The partial input contains only real second-stage contextual rows.
    # The exact real simulator reset cannot use them in its initial context.
    scope["rows"] = [row for row in scope["rows"] if json.loads(row[0])["previous_positive"] == "click"]
    incomplete = tmp_path / "partial.json"
    incomplete.write_bytes(canonical(scope).encode())
    pin = sha256(incomplete.read_bytes()).hexdigest()
    result = _cmd(tmp_path, "play-moving-frozen-offline", "--snapshot", incomplete,
                  "--expected-sha256", pin, "--authorize", "--seed", PLAY_SEEDS[0])
    assert result["actions"] == 0 and result["trace"] == [] and not result["terminal"]
    assert result["learning"]["abstention_code"] == "no_qualified_rule"
    assert list(tmp_path.iterdir()) == [incomplete]


def test_scope_and_ambiguity_rejected_even_with_recomputed_file_pin(trained, tmp_path, monkeypatch):
    artifact, digest, _ = trained
    raw = artifact.read_bytes()

    def must_not_construct(_):
        pytest.fail("invalid/unapproved policy reached simulator construction")

    monkeypatch.setattr(MovingPuzzle, "__init__", must_not_construct)
    with pytest.raises(ValueError, match="authorization"):
        frozen.play(artifact, digest)
    with pytest.raises(ValueError, match="SHA-256"):
        frozen.play(artifact, "0" * 64, authorize=True)
    mutated = tmp_path / "mutated.json"
    for key, value in (("game", "markers"), ("backend", "windows"), ("encoder", "other"),
                       ("capabilities", {}), ("image_size", [321, 240])):
        bad = json.loads(raw)
        bad["scope"][key] = value
        mutated.write_bytes(canonical(bad).encode())
        with pytest.raises(ValueError, match="scope"):
            frozen.play(mutated, sha256(mutated.read_bytes()).hexdigest(), authorize=True)
    for malformed in (raw + b" ", raw[:-1] + b',"schema_version":1}', b"a" * (frozen.MAX_BYTES + 1)):
        mutated.write_bytes(malformed)
        with pytest.raises(ValueError):
            frozen.play(mutated, sha256(malformed).hexdigest(), authorize=True)

    for index, value in ((2, True), (3, 720000000)):
        wrong = json.loads(raw)
        wrong["rows"][0][index] = value
        mutated.write_bytes(canonical(wrong).encode())
        with pytest.raises(ValueError, match="evidence value"):
            frozen.play(mutated, sha256(mutated.read_bytes()).hexdigest(), authorize=True)

    attack = json.loads(raw)
    # The genuine first training context included a losing alternate click;
    # all forged positives here are test data, not a simulator claim.
    first_context = next(r[0] for r in attack["rows"] if json.loads(r[0])["previous_positive"] is None)
    losing_click = next(r[1] for r in attack["rows"] if r[0] == first_context and r[2] < 0
                        and json.loads(r[1])["action"]["kind"] == "click")
    attack["rows"] = [r for r in attack["rows"] if r[:2] != [first_context, losing_click]]
    attack["rows"] += [[first_context, losing_click, 1, s] for s in (320000002, 320000003)]
    mutated.write_bytes(canonical(attack).encode())
    with pytest.raises(ValueError, match="Ambiguous"):
        frozen.play(mutated, sha256(mutated.read_bytes()).hexdigest(), authorize=True)


def test_play_uses_real_pre_dispatch_age_guard(trained, monkeypatch):
    artifact, digest, _ = trained
    record = Recording.event
    calls = []

    def delayed(self, kind, **kwargs):
        record(self, kind, **kwargs)
        if kind == "action_request":
            time.sleep(1.05)  # Age an actual recorded proposal; do not mock the clock.

    def unexpected_act(self, action):
        calls.append(action)
        pytest.fail("stale frozen proposal reached the simulator")

    monkeypatch.setattr(Recording, "event", delayed)
    monkeypatch.setattr(MovingPuzzle, "act", unexpected_act)
    with pytest.raises(DispatchInterrupted) as refusal:
        frozen.play(artifact, digest, authorize=True)
    assert refusal.value.reason == "proposal_age" and calls == []


def _fixture_db(trained, tmp_path):
    source = trained[0].parent / "retained-source" / "knowledge.sqlite3"
    out = tmp_path / source.name
    shutil.copyfile(source, out)
    return out


@pytest.mark.parametrize("query,args", [
    ("UPDATE metadata SET value=value||CAST(zeroblob(?) AS TEXT) WHERE key='environment'", (8 << 20,)),
    ("UPDATE live_learning_episodes SET seed=CAST(zeroblob(?) AS TEXT) WHERE rowid=1", (8 << 20,)),
    ("UPDATE live_learning_trials SET reward=zeroblob(?) WHERE rowid=1", (8 << 20,)),
    # Both valid prefixes exploited TEXT length's embedded-NUL behavior.
    ("UPDATE live_learning_trials SET context=context||CAST(zeroblob(?) AS TEXT) WHERE rowid=1", (8 << 20,)),
    ("UPDATE live_learning_trials SET rule=rule||CAST(zeroblob(?) AS TEXT) WHERE rowid=1", (8 << 20,)),
    ("UPDATE live_learning_trials SET context=context||CAST(zeroblob(?) AS TEXT) WHERE rowid=1", (3_000,)),
    ("UPDATE live_learning_trials SET rule=rule||CAST(zeroblob(?) AS TEXT) WHERE rowid=1", (5_000,)),
])
def test_export_rejects_bad_values_before_python_evidence_validation(trained, tmp_path, monkeypatch, query, args):
    dbfile = _fixture_db(trained, tmp_path)
    with closing(sqlite3.connect(dbfile)) as db, db:
        db.execute(query, args)

    def wrong(_):
        pytest.fail("untyped or over-budget data reached the Python evidence validator")

    monkeypatch.setattr(frozen, "_validated_rows", wrong)
    with pytest.raises((ValueError, sqlite3.DataError)):
        frozen.export_snapshot(tmp_path)
    assert list(tmp_path.iterdir()) == [dbfile]


def test_export_rejects_too_many_rows_and_leaves_utf16_legacy_available(trained, tmp_path):
    dbfile = _fixture_db(trained, tmp_path)
    with closing(sqlite3.connect(dbfile)) as db, db:
        db.executemany("INSERT INTO live_learning_episodes(session, scope, seed, steps) VALUES (?, ?, ?, 1)",
                       [(f"{i:032x}", frozen.LEDGER_SCOPE, 330000000 + i) for i in range(frozen.MAX_ROWS + 1)])
    with pytest.raises(ValueError, match="budget"):
        frozen.export_snapshot(tmp_path)

    source = trained[0].parent / "retained-source" / "knowledge.sqlite3"
    utf16 = tmp_path / "utf16"
    utf16.mkdir()
    with closing(sqlite3.connect(source)) as standard, closing(sqlite3.connect(utf16 / dbfile.name)) as other:
        other.execute("PRAGMA encoding='UTF-16'")
        other.executescript("\n".join(standard.iterdump()))
    ledger = LearningLedger(Profile(utf16), "moving", frozen.CAPS, variant="mixed-v2", read_only=True)
    assert len(ledger.rows()) == 17  # Legacy evaluation's reader remains unchanged.
    with pytest.raises(ValueError, match="UTF-8"):
        frozen.export_snapshot(utf16)


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_export_refuses_recognized_sidecar_without_opening_source(trained, tmp_path, monkeypatch, suffix):
    dbfile = _fixture_db(trained, tmp_path)
    sidecar = dbfile.with_name(dbfile.name + suffix)
    sidecar.write_bytes(b"leave alone")

    def unexpected(*_, **__):
        pytest.fail("export must not open a database with a sidecar")

    monkeypatch.setattr(sqlite3, "connect", unexpected)
    with pytest.raises(ValueError, match="quiescent"):
        frozen.export_snapshot(tmp_path)
    assert sidecar.read_bytes() == b"leave alone"


@pytest.mark.parametrize("fault", ["short", "no_hardlink"])
def test_export_failure_never_publishes_partial_destination_or_pin(trained, tmp_path, capsys, monkeypatch, fault):
    from cvplay.cli import main

    source = trained[0].parent / "retained-source"
    database = source / "knowledge.sqlite3"
    old = sha256(database.read_bytes()).hexdigest()
    if fault == "short":
        open_temp = frozen.NamedTemporaryFile

        class ShortWriter:
            def __init__(self, **kwargs):
                self.fp = open_temp(**kwargs)
                self.name = self.fp.name

            def __enter__(self):
                self.fp.__enter__()
                return self

            def __exit__(self, *args):
                return self.fp.__exit__(*args)

            def write(self, data):
                return self.fp.write(data[:17])

        monkeypatch.setattr(frozen, "NamedTemporaryFile", ShortWriter)
    else:
        def unsupported(*_):
            raise OSError("No atomic publication on this filesystem")

        monkeypatch.setattr(frozen.os, "link", unsupported)
    target = tmp_path / "not-published.json"
    with pytest.raises(SystemExit) as exc:
        main(["--profile", str(source), "freeze-moving-offline", "--output", str(target)])
    assert exc.value.code == 2 and not capsys.readouterr().out
    assert not list(tmp_path.iterdir()) and sha256(database.read_bytes()).hexdigest() == old


def test_export_rechecks_sidecars_before_returning_a_pin_input(trained, tmp_path, monkeypatch):
    dbfile = _fixture_db(trained, tmp_path)
    write_signal = dbfile.with_name(dbfile.name + "-wal")
    read_rows = frozen._export_rows

    def observed_change(db):
        rows = read_rows(db)
        write_signal.write_bytes(b"fixture simulates newly present sidecar")
        return rows

    monkeypatch.setattr(frozen, "_export_rows", observed_change)
    with pytest.raises(ValueError, match="quiescent"):
        frozen.export_snapshot(tmp_path)
    assert write_signal.read_bytes() == b"fixture simulates newly present sidecar"
