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


def _numbered_export(tmp_path):
    if not discovery_clip._SECURE_SCAN:
        pytest.skip("This platform lacks directory-descriptor scanning")
    profile, session, manifest = _prepared(tmp_path, timed=False)
    directory = tmp_path.resolve() / "export"
    directory.mkdir()
    # Creation order disagrees with presentation order, and repetitions
    # are not discarded.
    for index, name in [(3, "z.png"), (1, "z.png"), (2, "a.png")]:
        shutil.copyfile(manifest.parent / name, directory / f"frame-{index:03d}.png")
    return profile, session, directory


def _numbered_cli(profile, session, directory):
    return subprocess.run(
        [sys.executable, "-m", "cvplay.discovery_clip", "--profile", str(profile.root), "--session", session,
         "--numbered-frames", str(directory)], timeout=15, capture_output=True, text=True,
    )


def test_numbered_cli_replays_frame_order_without_claiming_offsets(tmp_path):
    profile, session, directory = _numbered_export(tmp_path)
    before = _database_contents(profile)
    directory_before = {path.name: path.read_bytes() for path in directory.iterdir()}
    result = _numbered_cli(profile, session, directory)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["source"] == "numbered_png" and report["clock"] == "order_only"
    first, second, third = report["samples"]
    assert [row["ordinal"] for row in report["samples"]] == [0, 1, 2]
    assert all(row["offset_ms"] is None for row in report["samples"])
    assert first["sha256"] == third["sha256"] != second["sha256"]
    assert [row["candidate"]["status"] for row in report["samples"]] == ["ambiguous", "exact", "ambiguous"]
    assert first["change_from_previous"] is None
    assert all(row["change_from_previous"]["frame_changed"] for row in (second, third))
    assert all(report[k] is False for k in ("capture_verified", "action_alignment", "reward_inferred",
                                             "dispatch_authority", "causal", "promotion"))
    assert _database_contents(profile) == before
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == directory_before


@pytest.mark.parametrize("entries, error", [
    ((), "contiguous"),
    (("frame-002.png",), "contiguous"),
    (("frame-001.png", "frame-003.png"), "contiguous"),
    (("frame-001.png", "frame-2.png"), "only numbered"),
    (("frame-001.png", "clip.json"), "only numbered"),
    (tuple(f"frame-{i:03d}.png" for i in range(1, 66)), "count budget"),
])
def test_numbered_rejects_bad_inventory_before_any_read(tmp_path, monkeypatch, entries, error):
    profile, session, directory = _numbered_export(tmp_path)
    for path in directory.iterdir():
        path.unlink()
    for entry in entries:
        (directory / entry).touch()

    def unexpected_read(*args):
        pytest.fail("Unsafe inventory must be rejected before member reads")

    monkeypatch.setattr(discovery_clip, "_read_member", unexpected_read)
    with pytest.raises(ValueError, match=error):
        discovery_clip.replay_numbered_frames(profile.root, session, directory)


@pytest.mark.parametrize("target", ["symlink", "fifo", "directory"])
def test_numbered_cli_rejects_nonregular_samples(tmp_path, target):
    profile, session, directory = _numbered_export(tmp_path)
    member = directory / "frame-002.png"
    member.unlink()
    if target == "symlink":
        member.symlink_to(directory / "frame-003.png")
    elif target == "fifo":
        os.mkfifo(member)
    else:
        member.mkdir()
    result = _numbered_cli(profile, session, directory)
    assert result.returncode == 2 and not result.stdout
    assert "regular files" in result.stderr or (target == "symlink" and "Errno" in result.stderr)


def test_numbered_reads_from_the_same_pinned_directory_as_inventory(tmp_path, monkeypatch):
    profile, session, directory = _numbered_export(tmp_path)
    before = discovery_clip.replay_numbered_frames(profile.root, session, directory)
    real_names = discovery_clip._numbered_names

    def rename_after_enumeration(fd):
        names = real_names(fd)
        directory.rename(directory.with_name("held"))
        directory.mkdir()
        for name in names:
            (directory / name).write_bytes(b"not the selected export")
        return names

    monkeypatch.setattr(discovery_clip, "_numbered_names", rename_after_enumeration)
    assert discovery_clip.replay_numbered_frames(profile.root, session, directory) == before


def test_numbered_rejects_symlinked_directory_and_parent_traversal(tmp_path):
    profile, session, directory = _numbered_export(tmp_path)
    alias = directory.with_name("alias")
    alias.symlink_to(directory, target_is_directory=True)
    with pytest.raises(OSError) as exc:
        discovery_clip.replay_numbered_frames(profile.root, session, alias)
    assert exc.value.errno in (errno.ELOOP, errno.ENOTDIR)
    with pytest.raises(ValueError, match="parent traversals"):
        discovery_clip.replay_numbered_frames(profile.root, session, directory / ".." / directory.name)


def test_numbered_reuses_existing_clip_budgets(tmp_path, monkeypatch):
    profile, session, directory = _numbered_export(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(discovery_clip, "MAX_CLIP_BYTES", (directory / "frame-001.png").stat().st_size)
        with pytest.raises(ValueError, match="encoded byte budget"):
            discovery_clip.replay_numbered_frames(profile.root, session, directory)
    monkeypatch.setattr(discovery_clip, "MAX_CLIP_PIXELS", 20 * 20 * 3 - 1)
    with pytest.raises(ValueError, match="decoded pixel budget"):
        discovery_clip.replay_numbered_frames(profile.root, session, directory)


def test_numbered_refuses_without_secure_scan_even_before_open(tmp_path, monkeypatch):
    monkeypatch.setattr(discovery_clip, "_SECURE_SCAN", False)

    def unexpected_open(*args, **kwargs):
        pytest.fail("Platform without secure directory enumeration must not open paths")

    monkeypatch.setattr(discovery_clip, "_open", unexpected_open)
    with pytest.raises(ValueError, match="requires safe directory-descriptor"):
        discovery_clip.replay_numbered_frames(tmp_path, "0" * 32, tmp_path / "export")


def test_numbered_refuses_sample_swapped_to_symlink_after_inventory(tmp_path, monkeypatch):
    profile, session, directory = _numbered_export(tmp_path)
    real_names = discovery_clip._numbered_names

    def swap_after_enumeration(fd):
        names = real_names(fd)
        member = directory / "frame-002.png"
        member.rename(tmp_path / "moved.png")
        member.symlink_to(tmp_path / "moved.png")
        return names

    monkeypatch.setattr(discovery_clip, "_numbered_names", swap_after_enumeration)
    with pytest.raises(OSError) as exc:
        discovery_clip.replay_numbered_frames(profile.root, session, directory)
    assert exc.value.errno == errno.ELOOP


@pytest.mark.parametrize("numbered", [False, True])
def test_static_pixels_with_different_png_encoding_do_not_count_as_rgb_change(tmp_path, numbered):
    from PIL import Image, PngImagePlugin

    profile, session, _ = _prepared(tmp_path, timed=False)
    if numbered and not discovery_clip._SECURE_SCAN:
        pytest.skip("This platform lacks secure clip directory scanning")
    directory = tmp_path.resolve() / "new-export"
    directory.mkdir()
    with Image.new("RGB", (20, 20), (255, 0, 0)) as red:
        red.save(directory / "frame-001.png", compress_level=1)
        info = PngImagePlugin.PngInfo()
        info.add_text("Test", "Different PNG encoding, identical decoded RGB")
        red.save(directory / "frame-002.png", compress_level=9, pnginfo=info)
        red.putpixel((0, 0), (254, 0, 0))  # below the region quantization
        red.save(directory / "frame-003.png", compress_level=1)
    if numbered:
        report = discovery_clip.replay_numbered_frames(profile.root, session, directory)
    else:
        manifest = directory / "samples.json"
        manifest.write_text(json.dumps(dict(schema_version=1, source="screenshots",
            samples=[{"file": f"frame-{n:03}.png"} for n in (1, 2, 3)])), encoding="utf-8")
        report = replay_clip(profile.root, session, manifest)
    first, reencoded, tiny = report["samples"]
    assert first["sha256"] != reencoded["sha256"] != tiny["sha256"]
    assert first["change_from_previous"] is None
    assert reencoded["change_from_previous"]["frame_changed"]
    assert not reencoded["change_from_previous"]["decoded_rgb_changed"]
    assert tiny["change_from_previous"]["decoded_rgb_changed"]
    assert not reencoded["change_from_previous"]["moved"] and not tiny["change_from_previous"]["moved"]
    assert not report["capture_verified"] and not report["causal"]


def test_rgb_change_unavailable_for_alpha_without_changing_candidate_lookup(tmp_path):
    from PIL import Image

    profile, session, _ = _prepared(tmp_path, timed=False)
    directory = tmp_path.resolve() / "rgba-export"
    directory.mkdir()
    with Image.new("RGB", (20, 20), "red") as red:
        red.save(directory / "rgb.png")
        red.save(directory / "trns.png", transparency=(255, 0, 0))
    with Image.new("RGBA", (20, 20), (255, 0, 0, 255)) as red:
        red.save(directory / "opaque-rgba.png")
        red.putpixel((0, 0), (255, 0, 0, 254))
        red.save(directory / "partial.png")
    manifest = directory / "samples.json"
    manifest.write_text(json.dumps(dict(schema_version=1, source="screenshots",
        samples=[{"file": name} for name in ("rgb.png", "opaque-rgba.png", "partial.png", "rgb.png",
                                             "trns.png", "opaque-rgba.png")])), encoding="utf-8")
    report = replay_clip(profile.root, session, manifest)
    assert [sample["change_from_previous"]["decoded_rgb_changed"] for sample in report["samples"][1:]] == (
        [False, None, None, None, None])
    # Exact PNG-based lookup still runs for every frame, and its contract
    # remains unchanged for the existing point-by-point query entry point.
    from cvplay.discovery_states import query_image
    names = ("rgb.png", "opaque-rgba.png", "partial.png", "rgb.png", "trns.png", "opaque-rgba.png")
    assert [sample["candidate"] for sample in report["samples"]] == [
        query_image(profile.root, session, (directory / name).read_bytes()) for name in names]


def _chunk(kind, data):
    from struct import pack
    from zlib import crc32

    return pack(">I", len(data)) + kind + data + pack(">I", crc32(kind + data))


def _assert_encoded_only_transition(tmp_path, first_png, second_png):
    from cvplay.discovery_states import query_image

    profile, session, manifest = _prepared(tmp_path, timed=False)
    images = [("first.png", first_png), ("second.png", second_png)]
    for name, png in images:
        (manifest.parent / name).write_bytes(png)
    manifest.write_text(json.dumps(dict(schema_version=1, source="screenshots",
        samples=[{"file": name} for name, _ in images])), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "cvplay.discovery_clip", "--profile", str(profile.root), "--session", session,
         str(manifest)], timeout=15, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    first, second = json.loads(result.stdout)["samples"]
    assert first["change_from_previous"] is None
    assert second["change_from_previous"]["frame_changed"]
    assert second["change_from_previous"]["decoded_rgb_changed"] is None
    assert [first["candidate"], second["candidate"]] == [
        query_image(profile.root, session, png) for _, png in images]


@pytest.mark.parametrize(("color_type", "pixels"), [
    # Pillow's RGB conversion saturates both distinct I;16 grayscale samples.
    (0, [(256,), (257,)]),
    # Pillow's RGB decoder keeps only the high byte of each RGB sample.
    (2, [(65534, 0, 0), (65535, 0, 0)]),
    # Pillow's RGBA decoder sees both alpha values as fully opaque (255).
    (6, [(65535, 0, 0, 65280), (65535, 0, 0, 65535)]),
])
def test_rgb_change_unavailable_for_16_bit_png_without_changing_candidate_lookup(tmp_path, color_type, pixels):
    from io import BytesIO
    from struct import pack
    from zlib import compress

    from PIL import Image

    images = []
    reduced_pixels = []
    for pixel in pixels:
        row = b"\0" + pack(">" + "H" * len(pixel), *pixel) * 20
        png = b"".join([
            b"\x89PNG\r\n\x1a\n",
            _chunk(b"IHDR", pack(">IIBBBBB", 20, 20, 16, color_type, 0, 0, 0)),
            _chunk(b"IDAT", compress(row * 20)),
            _chunk(b"IEND", b""),
        ])
        with Image.open(BytesIO(png)) as image, image.convert("RGB") as rgb:
            reduced_pixels.append(rgb.getpixel((0, 0)))
        images.append(png)
    assert reduced_pixels[0] == reduced_pixels[1]
    _assert_encoded_only_transition(tmp_path, *images)


@pytest.mark.parametrize("position", ["before-data", "after-data"])
def test_rgb_change_unavailable_for_duplicate_ihdr_accepted_by_pillow(tmp_path, position):
    from io import BytesIO
    from struct import pack
    from zlib import compress

    from PIL import Image

    header8 = _chunk(b"IHDR", pack(">IIBBBBB", 20, 20, 8, 6, 0, 0, 0))
    header16 = _chunk(b"IHDR", pack(">IIBBBBB", 20, 20, 16, 6, 0, 0, 0))
    data8 = _chunk(b"IDAT", compress((b"\0" + bytes((255, 0, 0, 255)) * 20) * 20))
    # Pixel alpha 65280 is nonopaque in the authoritative second 16-bit header,
    # but Pillow presents this as alpha 255 after dropping the low byte.
    data16 = _chunk(b"IDAT", compress((b"\0" + pack(">4H", 65535, 0, 0, 65280) * 20) * 20))
    end = _chunk(b"IEND", b"")
    magic = b"\x89PNG\r\n\x1a\n"
    normal = magic + header8 + data8 + end
    ambiguous = (magic + header8 + header16 + data16 + end if position == "before-data" else
                 magic + header8 + data8 + header16 + end)
    with Image.open(BytesIO(ambiguous)) as image:
        assert image.getpixel((0, 0)) == (255, 0, 0, 255)
    _assert_encoded_only_transition(tmp_path, normal, ambiguous)


@pytest.mark.parametrize("case", ["over-budget", "late-trns", "trailing-chunk", "bad-terminal-crc"])
def test_rgb_change_unavailable_when_png_structure_is_not_proven(tmp_path, case):
    from io import BytesIO

    from PIL import Image

    from cvplay.discovery_states import _comparable_png

    with Image.new("RGB", (20, 20), "red") as red, BytesIO() as raw:
        red.save(raw, format="PNG")
        normal = raw.getvalue()
    if case == "over-budget":
        metadata = _chunk(b"tEXt", b"Note\0repeat")
        end = normal[-12:]
        assert _comparable_png(normal[:-12] + metadata * 4093 + end)
        ambiguous = normal[:-12] + metadata * 4094 + end
    elif case == "late-trns":
        ambiguous = normal[:-12] + _chunk(b"tRNS", b"\0\xff\0\0\0\0") + normal[-12:]
    elif case == "trailing-chunk":
        ambiguous = normal + _chunk(b"IHDR", normal[16:29])
    else:
        ambiguous = normal[:-1] + bytes((normal[-1] ^ 1,))
    _assert_encoded_only_transition(tmp_path, normal, ambiguous)


def test_rgb_change_ignores_icc_but_respects_palette_transparency(tmp_path):
    from PIL import Image

    image_cms = pytest.importorskip("PIL.ImageCms")
    profile, session, manifest = _prepared(tmp_path, timed=False)
    icc = image_cms.ImageCmsProfile(image_cms.createProfile("sRGB")).tobytes()
    with Image.new("RGB", (20, 20), "red") as red:
        red.save(manifest.parent / "rgb.png")
        red.save(manifest.parent / "icc-tagged.png", icc_profile=icc)
    with Image.new("P", (20, 20), 0) as red:
        red.putpalette([255, 0, 0, 0, 255, 0])
        red.save(manifest.parent / "palette.png", bits=1)
        # No sample uses the declared transparent palette entry.
        red.save(manifest.parent / "palette-trns.png", bits=1, transparency=1)
    names = ("rgb.png", "icc-tagged.png", "palette.png", "palette-trns.png")
    manifest.write_text(json.dumps(dict(schema_version=1, source="screenshots",
        samples=[{"file": name} for name in names])), encoding="utf-8")
    samples = replay_clip(profile.root, session, manifest)["samples"]
    differences = [sample["change_from_previous"] for sample in samples[1:]]
    assert all(difference["frame_changed"] and not difference["moved"] for difference in differences)
    assert [difference["decoded_rgb_changed"] for difference in differences] == [False, False, None]
