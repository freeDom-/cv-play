"""Verify that backup/restore retains route evidence, not just its SQLite pins."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from PIL import Image

from cvplay import discovery_route_qualification as fixture
from cvplay.app_profiles import ManagedProfiles
from cvplay.discovery_evidence import import_recording
from cvplay.discovery_clip import _SECURE_OPEN


def _cli(module, *args):
    project = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-B", "-m", module, *map(str, args)],
        cwd=project, check=True, capture_output=True, text=True, timeout=30,
    )
    return json.loads(result.stdout)


def _fixture_run(private, profile, artifact, digest, name):
    """Use the existing independently validated, socket-free evaluator."""
    report = private / name
    env = {key: value for key, value in os.environ.items()
           if os.name == "nt" and key.upper() in ("SYSTEMROOT", "WINDIR")}
    subprocess.run(
        [sys.executable, "-I", "-B", "-S", "-c", fixture._BOOTSTRAP,
         str(Path(fixture.__file__).resolve()), str(Path(Image.__file__).resolve()),
         str(profile), str(artifact), digest, str(report)],
        cwd=private, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, check=True, timeout=fixture._RESULT_LIMIT_SECONDS,
    )
    outcome = fixture._read_result(report, digest)
    assert outcome["passed"] and outcome["goal_observed"]
    assert outcome["run"]["route_qualification"]["verified"] == 2
    assert outcome["run"]["reasoning_requests"] == outcome["run"]["reasoning_actions"] == 0
    assert not any(outcome[key] for key in ("native", "game_qualified", "approved_for_play", "promotion"))
    return outcome["fixture_deliveries"]


def _recording_hashes(profile, sessions):
    hashes = {}
    for session in sessions:
        records = list((profile / "sessions" / session).iterdir())
        assert any(p.suffix == ".png" for p in records)
        assert any(p.name == "events.jsonl" for p in records)
        for path in records:
            assert path.is_file() and not path.is_symlink()
            digest = sha256(path.read_bytes()).hexdigest()
            if path.suffix == ".png":
                assert path.stem == digest
            hashes[(session, path.name)] = digest
    return hashes


def test_restored_workspace_retains_route_pins_and_raw_recordings(tmp_path):
    # The fixture uses the native-shaped evidence format, but no display or
    # native environment is opened. The managed profile is disposable.
    tmp_path = tmp_path.resolve()
    workspace = tmp_path / "workspace"
    caps = fixture._CAPS.describe()
    info = ManagedProfiles(workspace).create({
        "label": "Offline route fixture", "game": fixture._EVIDENCE_FORMAT_ENV,
        "capabilities": {key: caps[key] for key in ("keys", "extended", "buttons")},
    })
    profile = workspace / "profiles" / info["id"]
    candidate = fixture._train_fixture(profile)
    artifact = profile / "frozen.json"
    artifact.write_bytes(candidate.data)
    payload = json.loads(candidate.data)
    source_ids = [pin["session"] for pin in payload["route_receipt"]["sources"]]
    trial_id = payload["offline_replay"]["trial"]
    sessions = source_ids + [trial_id]
    assert len(source_ids) == 2 and len(set(sessions)) == 3
    expected_raw = _recording_hashes(profile, sessions)
    before = _fixture_run(tmp_path, profile, artifact, candidate.digest, "before.json")

    storage = "workspace-storage"
    backups = tmp_path / "backups"
    saved = _cli("cvplay.cli", storage, "backup", "--workspace", workspace, "--backup", backups)
    backup = backups / saved["id"]
    assert _cli("cvplay.cli", storage, "verify", "--backup", backup)["verified"]
    restored = tmp_path / "restored"
    assert _cli("cvplay.cli", storage, "restore", "--workspace", restored, "--backup", backup)["restored"]
    copy = restored / "profiles" / info["id"]
    frozen = copy / artifact.name
    assert frozen.read_bytes() == candidate.data
    assert _recording_hashes(copy, sessions) == expected_raw

    def verify(*options):
        return _cli(
            "cvplay.discovery_candidate_route", "verify", "--profile", copy, "--candidate", frozen,
            "--candidate-sha256", candidate.digest, "--scope-sha256", fixture._SCOPE, *options,
        )

    assert verify() == {
        "candidate_sha256": candidate.digest, "offline_evidence_matches": True,
        "executable": False, "approved_for_play": False,
    }
    if _SECURE_OPEN:
        raw = verify("--raw-recordings-root", copy / "sessions")
        assert raw["raw_recording_count"] == 3 and raw["referenced_png_bytes_verified"]
    assert _fixture_run(tmp_path, copy, frozen, candidate.digest, "after.json") == before

    # Invalidate a raw frame only in the throwaway restored copy. The pinned
    # SQLite evidence still checks; the recording importer checks the file.
    recording = copy / "sessions" / source_ids[0]
    with (recording / "events.jsonl").open(encoding="utf-8") as handle:
        initial = next(row for row in map(json.loads, handle) if row["event"] == "initial_observation")
    (recording / initial["frame"]).rename(tmp_path / "withheld.png")
    assert verify()["offline_evidence_matches"]
    if _SECURE_OPEN:
        with pytest.raises(subprocess.CalledProcessError) as failure:
            verify("--raw-recordings-root", copy / "sessions")
        assert failure.value.returncode == 2 and not failure.value.stdout
    with pytest.raises(ValueError, match="Missing or unsafe recording member"):
        import_recording(copy, source_ids[0], fixture._GAME)
    assert _recording_hashes(profile, sessions) == expected_raw
