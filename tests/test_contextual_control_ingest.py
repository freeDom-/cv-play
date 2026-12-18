from contextlib import closing
import json
import subprocess
import sys

import pytest

from cvplay.contextual_control_ingest import inspect_recording
from cvplay.discovery_evidence import import_recording
from cvplay.storage import Profile
from test_discovery_evidence import sample
from test_native_control_memory import Moving, explore
from test_native_hybrid import mocked_native  # noqa: F401


@pytest.mark.parametrize("passive", [False, True])
def test_v1_hybrid_frames_are_not_control_trials(tmp_path, passive):
    profile, recording, _ = sample(tmp_path, passive=passive)
    import_recording(profile.root, recording.id, "test")
    result = inspect_recording(profile.root, recording.id)
    assert result["status"] == "ineligible"
    assert result["capture_size"] == [20, 20]
    assert result["action_kinds"] == {"tap": 1}
    assert result["actions_with_multiple_post_action_frames"] == int(passive)
    assert "no_matched_no_action_window" in result["reasons"]
    assert "no_verified_encoder" in result["reasons"]
    assert "no_verified_settled_sampling_schedule" in result["reasons"]
    assert ("no_multi_frame_post_action_window" in result["reasons"]) == (not passive)
    assert result["eligible_trials"] == result["matched_no_action_windows"] == 0
    assert not result["control_ledger_written"]
    assert not result["reward_inferred"]
    assert not result["dispatch_authority"]
    with closing(profile.connect()) as db:
        assert db.execute(
            "SELECT name FROM sqlite_master WHERE name LIKE 'contextual_control_%'"
        ).fetchall() == []


def test_requires_a_receipt_and_revalidates_source_frames(tmp_path):
    profile, recording, after = sample(tmp_path)
    with pytest.raises(ValueError, match="Import"):
        inspect_recording(profile.root, recording.id)
    import_recording(profile.root, recording.id, "test")
    (recording.path / after).write_bytes(b"not the recorded frame")
    with pytest.raises(ValueError, match="hash mismatch"):
        inspect_recording(profile.root, recording.id)


def test_refuses_stale_receipt_or_binding(tmp_path):
    profile, recording, _ = sample(tmp_path)
    import_recording(profile.root, recording.id, "test")
    with closing(profile.connect()) as db, db:
        row, = db.execute("SELECT evidence FROM discovery_recordings_v1").fetchone()
        db.execute("UPDATE discovery_recordings_v1 SET evidence=?", (row + " ",))
    with pytest.raises(ValueError, match="differs"):
        inspect_recording(profile.root, recording.id)
    with closing(profile.connect()) as db, db:
        db.execute("UPDATE discovery_recordings_v1 SET evidence=?", (row,))
        db.execute("UPDATE metadata SET value='windows' WHERE key='environment'")
    with pytest.raises(ValueError, match="bound native profile"):
        inspect_recording(profile.root, recording.id)


def test_command_uses_existing_import_without_creating_trial_tables(tmp_path):
    profile, recording, _ = sample(tmp_path)
    import_recording(profile.root, recording.id, "test")
    output = subprocess.run(
        [sys.executable, "-m", "cvplay.contextual_control_ingest", "--profile",
         str(profile.root), "--session", recording.id],
        check=True, capture_output=True, text=True,
    )
    result = json.loads(output.stdout)
    assert result["source_session"] == recording.id
    assert result["status"] == "ineligible"
    assert not result["control_ledger_written"]


def test_existing_native_exploration_producer_has_no_contextual_trials(
    tmp_path, mocked_native, monkeypatch
):
    from cvplay import windows

    monkeypatch.setattr(windows, "WindowsGame", Moving)
    profile = Profile(tmp_path)
    session = explore(profile, True, 3)["session"]
    receipt = import_recording(profile.root, session, "test")
    assert receipt["control_ledger_link"]
    result = inspect_recording(profile.root, session)
    assert result["action_kinds"] == {"tap": 3}
    assert "no_multi_frame_post_action_window" in result["reasons"]
    assert result["status"] == "ineligible"
    assert not result["control_ledger_written"]
