from contextlib import closing
import json
import shutil
import subprocess
import sys

import pytest

from cvplay.actions import ActionCapabilities
from cvplay.discovery_clip import replay_clip
from cvplay.discovery_evidence import import_recording
from cvplay.discovery_states import index_session
from cvplay.storage import Profile, Recording
from test_discovery_evidence import sample
from test_temporal import frame


def _prepared(tmp_path, *, timed):
    profile, recording, green = sample(tmp_path / "profile")
    import_recording(profile.root, recording.id, "game")
    index_session(profile.root, recording.id)
    red = next(path for path in recording.path.glob("*.png") if path.name != green)
    clip = tmp_path / "clip"
    clip.mkdir()
    shutil.copyfile(red, clip / "z.png")
    shutil.copyfile(recording.path / green, clip / "a.png")
    rows = [{"file": name} for name in ("z.png", "a.png", "z.png", "z.png")]
    if timed:
        for i, row in enumerate(rows):
            row["offset_ms"] = i * 125
    manifest = clip / "manifest.json"
    manifest.write_text(json.dumps(dict(schema_version=1, source="video_keyframes" if timed else "screenshots",
                                        samples=rows)), encoding="utf-8")
    return profile, recording.id, manifest


def _database_contents(profile):
    with closing(profile.connect()) as db:
        return "\n".join(db.iterdump())


def test_cli_replays_manifest_order_with_non_authoritative_clock(tmp_path):
    profile, session, manifest = _prepared(tmp_path, timed=True)
    before = _database_contents(profile)
    result = subprocess.run(
        [sys.executable, "-m", "cvplay.discovery_clip", "--profile", str(profile.root), "--session", session,
         str(manifest)], check=True, capture_output=True, text=True,
    )
    report = json.loads(result.stdout)
    assert report["source"] == "video_keyframes"
    assert report["clock"] == "user_supplied_relative_ms"
    assert report["candidate_counts"] == {"ambiguous": 3, "exact": 1}
    assert [row["offset_ms"] for row in report["samples"]] == [0, 125, 250, 375]
    assert [row["ordinal"] for row in report["samples"]] == list(range(4))
    first, second, third, fourth = report["samples"]
    assert first["sha256"] == third["sha256"] == fourth["sha256"] != second["sha256"]
    assert first["change_from_previous"] is None
    assert second["change_from_previous"]["frame_changed"]
    assert not fourth["change_from_previous"]["frame_changed"]
    assert all(report[k] is False for k in ("capture_verified", "action_alignment", "dispatch_authority",
                                             "causal", "promotion"))
    assert _database_contents(profile) == before


def test_screenshot_sequence_without_clock_and_stale_index_refusal(tmp_path):
    profile, session, manifest = _prepared(tmp_path, timed=False)
    report = replay_clip(profile.root, session, manifest)
    assert report["clock"] == "order_only"
    assert all(row["offset_ms"] is None for row in report["samples"])
    with closing(profile.connect()) as db, db:
        db.execute("UPDATE discovery_state_session_v1 SET evidence=?", ("0" * 64,))
    with pytest.raises(ValueError, match="Index the current discovery evidence"):
        replay_clip(profile.root, session, manifest)


@pytest.mark.parametrize("change, message", [
    (lambda obj: obj["samples"][0].update(file="../outside.png"), "simple PNG filenames"),
    (lambda obj: obj["samples"][1].pop("offset_ms"), "all or no offsets"),
    (lambda obj: obj["samples"][1].update(offset_ms=0), "strictly increase"),
    (lambda obj: obj["samples"][0].update(offset_ms=True), "strictly increase"),
    (lambda obj: obj.update(audio=True), "Invalid ordered PNG clip manifest"),
])
def test_rejects_unscoped_paths_ambiguous_time_and_unknown_metadata(tmp_path, change, message):
    profile, session, manifest = _prepared(tmp_path, timed=True)
    raw = json.loads(manifest.read_text())
    change(raw)
    manifest.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        replay_clip(profile.root, session, manifest)


def test_refuses_symlinked_sample(tmp_path):
    profile, session, manifest = _prepared(tmp_path, timed=False)
    sample_path = manifest.parent / "a.png"
    outside = tmp_path / "outside.png"
    sample_path.rename(outside)
    try:
        sample_path.symlink_to(outside)
    except OSError as exc:
        pytest.skip(str(exc))
    with pytest.raises(ValueError, match="unsafe recording member"):
        replay_clip(profile.root, session, manifest)


def test_enforces_encoded_and_decoded_aggregate_limits(tmp_path, monkeypatch):
    profile, session, manifest = _prepared(tmp_path, timed=False)
    with monkeypatch.context() as patch:
        patch.setattr("cvplay.discovery_clip.MAX_CLIP_BYTES", (manifest.parent / "z.png").stat().st_size)
        with pytest.raises(ValueError, match="encoded byte budget"):
            replay_clip(profile.root, session, manifest)
    monkeypatch.setattr("cvplay.discovery_clip.MAX_CLIP_PIXELS", 20 * 20 * 4 - 1)
    with pytest.raises(ValueError, match="decoded pixel budget"):
        replay_clip(profile.root, session, manifest)


def test_bad_png_stops_whole_report(tmp_path):
    profile, session, manifest = _prepared(tmp_path, timed=False)
    (manifest.parent / "a.png").write_bytes(b"not a PNG")
    result = subprocess.run(
        [sys.executable, "-m", "cvplay.discovery_clip", "--profile", str(profile.root), "--session", session,
         str(manifest)], capture_output=True, text=True,
    )
    assert result.returncode == 2 and not result.stdout
    assert "Invalid PNG at clip sample 1" in result.stderr


def test_reuses_local_motion_tracking_without_claiming_action_alignment(tmp_path):
    profile = Profile(tmp_path / "profile")
    profile.bind_environment("windows")
    rec = Recording(profile.root)
    first, shifted = frame(20), frame(80)
    rec.event("session_context", environment="windows", mode="explore")
    rec.event("configuration", mode="hybrid", action_capabilities=ActionCapabilities(("a",)).describe())
    rec.event("initial_observation", frame=rec.frame(first))
    rec.event("session_end", steps=0, stop="deadline")
    import_recording(profile.root, rec.id, "menu")
    index_session(profile.root, rec.id)
    (tmp_path / "a.png").write_bytes(first.png)
    (tmp_path / "b.png").write_bytes(shifted.png)
    manifest = tmp_path / "clip.json"
    manifest.write_text(json.dumps(dict(schema_version=1, source="video_keyframes",
                                       samples=[{"file": "a.png"}, {"file": "b.png"}])), encoding="utf-8")
    report = replay_clip(profile.root, rec.id, manifest)
    assert report["samples"][0]["candidate"]["status"] == "exact"
    assert report["samples"][1]["change_from_previous"]["moved"][0]["delta"][0] > .1
    assert not report["action_alignment"] and not report["causal"]
