from contextlib import closing
import json
import shutil
import subprocess
import sys

import pytest
from PIL import Image

from cvplay.actions import ActionCapabilities
from cvplay.core import Observation
from cvplay.discovery_evidence import import_recording
from cvplay.native_control_memory import ControlMemory
from cvplay.storage import Profile, Recording
from test_native_control_memory import Moving, explore
from test_native_hybrid import mocked_native  # noqa: F401


def sample(root, *, environment="linux-x11", mode="explore", stop="action budget",
           passive=True, changed=False, end=True, initialize=True, key="a",
           reward=None, reward_source="native"):
    profile = Profile(root)
    if initialize:
        profile.bind_environment(environment)
    recording = Recording(root)
    recording.event("session_context", environment=environment, mode=mode)
    recording.event("configuration", mode="hybrid", action_capabilities=ActionCapabilities(("a",)).describe())
    red = recording.frame(Observation.from_image(Image.new("RGB", (20, 20), "red")))
    green = recording.frame(Observation.from_image(Image.new("RGB", (20, 20), "green")))
    recording.event("initial_observation", frame=red, geometry=[2, 3, 22, 23])
    recording.event("action_request", step=0, key=key, action={"kind": "tap", "key": key},
                    before=red, geometry=[2, 3, 22, 23])
    label = {} if reward_source is None else {"reward_source": reward_source}
    recording.event("action_result", step=0, after=green, reward=reward,
                    terminal=False, geometry=[2, 3, 23 if changed else 22, 23], **label)
    if passive:
        recording.event("temporal_sample", step=0, frame=red, geometry=[2, 3, 22, 23])
    if end:
        recording.event("session_end", steps=1, stop=stop, terminal=False)
    return profile, recording, green


def test_cli_import_windows_recording_and_reopen_ledger(tmp_path, mocked_native, monkeypatch):
    from cvplay import windows
    monkeypatch.setattr(windows, "WindowsGame", Moving)
    profile = Profile(tmp_path)
    session = explore(profile, True, 3)["session"]
    output = subprocess.run([sys.executable, "-m", "cvplay.cli", "--profile", str(tmp_path),
                             "discovery-import", session, "--game", "marble-age"],
                            check=True, text=True, capture_output=True)
    view = json.loads(output.stdout)
    assert view["actions"] == 3 and view["control_ledger_link"] and not view["promotion"]
    assert import_recording(tmp_path, session, "marble-age")["status"] == "already_imported"
    assert profile.history() == [] and profile.champion() == (None, [])
    assert ControlMemory(profile, ActionCapabilities(("a", "w")), None).load()["w"] == (2, 2)


def test_ordered_frame_window_and_exact_duplicate(tmp_path):
    profile, rec, _ = sample(tmp_path)
    assert import_recording(profile.root, rec.id, "roguelike")["status"] == "imported"
    second = "a" * 32
    shutil.copytree(rec.path, rec.path.parent / second)
    duplicate = import_recording(profile.root, second, "roguelike")
    assert duplicate["status"] == "duplicate" and duplicate["source_session"] == rec.id
    with pytest.raises(ValueError, match="different evidence or scope"):
        import_recording(profile.root, second, "other")
    with closing(profile.connect()) as db:
        raw, = db.execute("SELECT evidence FROM discovery_recordings_v1").fetchone()
        assert db.execute("SELECT COUNT(*) FROM discovery_recordings_v1").fetchone() == (1,)
    body = json.loads(raw)
    action, = body["actions"]
    assert action["reward_source"] == "unknown" and action["reward"] is None
    frames = action["frames"]
    assert [f["role"] for f in frames] == ["before", "result", "passive"]
    assert frames[0]["sha256"] == frames[2]["sha256"]
    assert frames[0]["elapsed"] <= frames[1]["elapsed"] <= frames[2]["elapsed"]


@pytest.mark.parametrize(("kwargs", "error"), [
    ({"end": False}, "did not complete"),
    ({"stop": "cancelled"}, "Interrupted or incomplete"),
    ({"changed": True}, "geometry changed"),
    ({"mode": "evaluate"}, "explore or learn"),
    ({"initialize": False}, "profile environment"),
    ({"key": "b"}, "allowlist"),
])
def test_refused_import_leaves_profile_unchanged(tmp_path, kwargs, error):
    profile, rec, _ = sample(tmp_path, **kwargs)
    with pytest.raises(ValueError, match=error):
        import_recording(profile.root, rec.id, "game")
    with closing(profile.connect()) as db:
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='discovery_recordings_v1'").fetchone() is None


def test_corrupt_png_and_byte_limit(tmp_path, monkeypatch):
    profile, rec, green = sample(tmp_path, passive=False)
    monkeypatch.setattr("cvplay.discovery_evidence.MAX_DATA_BYTES", 1)
    with pytest.raises(ValueError, match="byte budget"):
        import_recording(profile.root, rec.id, "game")
    monkeypatch.undo()
    image = rec.path / green
    image.write_bytes(image.read_bytes() + b"bad")
    with pytest.raises(ValueError, match="hash mismatch"):
        import_recording(profile.root, rec.id, "game")


def test_capacity_does_not_evict_or_break_retry(tmp_path, monkeypatch):
    profile, first, _ = sample(tmp_path)
    # Different evidence even if both traces have identical clock offsets.
    _, second, _ = sample(tmp_path, passive=False)
    monkeypatch.setattr("cvplay.discovery_evidence.MAX_IMPORTS", 1)
    import_recording(profile.root, first.id, "first")
    with pytest.raises(ValueError, match="capacity reached"):
        import_recording(profile.root, second.id, "first")
    assert import_recording(profile.root, first.id, "first")["status"] == "already_imported"


def test_pixel_budget_and_unsafe_frame_member(tmp_path, monkeypatch):
    profile, rec, green = sample(tmp_path)
    monkeypatch.setattr("cvplay.discovery_evidence.MAX_DECODED_PIXELS", 399)
    with pytest.raises(ValueError, match="pixel budget"):
        import_recording(profile.root, rec.id, "game")
    monkeypatch.undo()
    image = rec.path / green
    target = tmp_path / "linked-image.png"
    image.replace(target)
    try:
        image.symlink_to(target)
    except OSError:
        pytest.skip("Symlink creation unavailable")
    with pytest.raises(ValueError, match="unsafe recording member"):
        import_recording(profile.root, rec.id, "game")
