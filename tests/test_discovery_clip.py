from contextlib import closing
import errno
import json
import os
import shutil
import subprocess
import sys

import pytest

from cvplay import discovery_clip
from cvplay.actions import ActionCapabilities
from cvplay.discovery_clip import replay_clip
from cvplay.discovery_evidence import import_recording
from cvplay.discovery_states import index_session
from cvplay.storage import Profile, Recording
from test_discovery_evidence import sample
from test_temporal import frame


def _requires_secure_open():
    if not discovery_clip._SECURE_OPEN:
        pytest.skip("This platform lacks secure clip directory opens")


def _prepared(tmp_path, *, timed):
    _requires_secure_open()
    profile, recording, green = sample(tmp_path / "profile")
    import_recording(profile.root, recording.id, "game")
    index_session(profile.root, recording.id)
    red = next(path for path in recording.path.glob("*.png") if path.name != green)
    clip = tmp_path.resolve() / "clip"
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
    with pytest.raises(OSError) as exc:
        replay_clip(profile.root, session, manifest)
    assert exc.value.errno == errno.ELOOP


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
    _requires_secure_open()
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
    manifest = tmp_path.resolve() / "clip.json"
    manifest.write_text(json.dumps(dict(schema_version=1, source="video_keyframes",
                                       samples=[{"file": "a.png"}, {"file": "b.png"}])), encoding="utf-8")
    report = replay_clip(profile.root, rec.id, manifest)
    assert report["samples"][0]["candidate"]["status"] == "exact"
    assert report["samples"][1]["change_from_previous"]["moved"][0]["delta"][0] > .1
    assert not report["action_alignment"] and not report["causal"]

@pytest.mark.parametrize("filename", ["manifest.json", "a.png"])
def test_swap_to_symlink_before_open_refuses_member(tmp_path, monkeypatch, filename):
    profile, session, manifest = _prepared(tmp_path, timed=False)
    path = manifest.parent / filename
    outside = tmp_path / "outside-test-file"
    outside.write_bytes(path.read_bytes())
    # Inject a harmless symlink at the precise open boundary.
    real_open = discovery_clip._open

    def swap(name, flags, *, dir_fd=None):
        if name == filename and dir_fd is not None:
            path.unlink()
            path.symlink_to(outside)
        return real_open(name, flags, dir_fd=dir_fd)

    monkeypatch.setattr(discovery_clip, "_open", swap)
    with pytest.raises(OSError) as exc:
        replay_clip(profile.root, session, manifest)
    assert exc.value.errno == errno.ELOOP


@pytest.mark.parametrize("filename", ["manifest.json", "a.png"])
def test_fifo_member_is_refused_without_waiting(tmp_path, filename):
    profile, session, manifest = _prepared(tmp_path, timed=False)
    blocked = manifest.parent / filename
    blocked.unlink()
    os.mkfifo(blocked)
    result = subprocess.run(
        [sys.executable, "-m", "cvplay.discovery_clip", "--profile", str(profile.root), "--session", session,
         str(manifest)], timeout=15, capture_output=True, text=True,
    )
    assert result.returncode == 2 and not result.stdout
    assert "Clip members must be regular files" in result.stderr


def test_directory_rename_does_not_change_open_parent(tmp_path, monkeypatch):
    profile, session, manifest = _prepared(tmp_path, timed=False)
    real_read = discovery_clip._read_member
    held = tmp_path / "held"

    def rename_after_manifest(fd, name, maximum):
        data = real_read(fd, name, maximum)
        if name == manifest.name:
            manifest.parent.rename(held)
            manifest.parent.mkdir()
            (manifest.parent / "a.png").write_bytes(b"not the selected sample")
            (manifest.parent / "z.png").write_bytes(b"not the selected sample")
        return data

    monkeypatch.setattr(discovery_clip, "_read_member", rename_after_manifest)
    report = replay_clip(profile.root, session, manifest)
    assert report["candidate_counts"] == {"ambiguous": 3, "exact": 1}


def test_symlinked_parent_component_is_refused(tmp_path):
    profile, session, manifest = _prepared(tmp_path, timed=False)
    symlink = tmp_path.resolve() / "other-parent"
    symlink.symlink_to(manifest.parent, target_is_directory=True)
    with pytest.raises(OSError) as exc:
        replay_clip(profile.root, session, symlink / manifest.name)
    assert exc.value.errno in (errno.ELOOP, errno.ENOTDIR)


def test_refuses_platforms_without_secure_file_opens(tmp_path, monkeypatch):
    monkeypatch.setattr(discovery_clip, "_SECURE_OPEN", False)
    with pytest.raises(ValueError, match="requires safe no-follow directory-relative"):
        replay_clip(tmp_path, "0" * 32, tmp_path / "clip.json")


def test_swap_parent_to_symlink_before_open_refuses_alias(tmp_path, monkeypatch):
    profile, session, manifest = _prepared(tmp_path, timed=False)
    real_open = discovery_clip._open

    def swap(name, flags, *, dir_fd=None):
        if name == manifest.parent.name and dir_fd is not None and flags & os.O_DIRECTORY:
            renamed = tmp_path / "renamed-clip"
            manifest.parent.rename(renamed)
            manifest.parent.symlink_to(renamed, target_is_directory=True)
        return real_open(name, flags, dir_fd=dir_fd)

    monkeypatch.setattr(discovery_clip, "_open", swap)
    with pytest.raises(OSError) as exc:
        replay_clip(profile.root, session, manifest)
    assert exc.value.errno in (errno.ELOOP, errno.ENOTDIR)
