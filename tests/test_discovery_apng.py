from hashlib import sha256
from io import BytesIO
import errno
import json
import os
from struct import pack, unpack
import subprocess
import sys
from zlib import compress, crc32

from PIL import Image, PngImagePlugin
import pytest

from cvplay import _discovery_apng, discovery_clip
from test_discovery_clip import _database_contents, _prepared


def _write_apng(path, frames, **kwargs):
    frames[0].save(
        path, format="PNG", save_all=True, append_images=frames[1:],
        duration=[13, 500, 7][:len(frames)], loop=999, **kwargs,
    )


def _indexed_clip(tmp_path):
    profile, session, manifest = _prepared(tmp_path, timed=False)
    images = []
    for name in ("z.png", "a.png", "z.png"):
        with Image.open(manifest.parent / name) as frame:
            images.append(frame.convert("RGB"))
    clip = manifest.parent / "tile.apng"
    _write_apng(clip, images)
    return profile, session, clip


def _cli(profile, session, path):
    return subprocess.run(
        [sys.executable, "-m", "cvplay.discovery_clip", "--profile", str(profile.root), "--session", session,
         "--apng", str(path)], timeout=15, capture_output=True, text=True,
    )


def test_replays_real_apng_in_order_through_cli_without_a_claimed_clock(tmp_path):
    profile, session, clip = _indexed_clip(tmp_path)
    before = _database_contents(profile)
    result = _cli(profile, session, clip)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["source"] == "animated_png"
    assert report["clock"] == "order_only"
    assert report["container_sha256"] == sha256(clip.read_bytes()).hexdigest()
    assert report["sample_digest"] == "derived_static_rgb_png_sha256"
    assert [row["ordinal"] for row in report["samples"]] == [0, 1, 2]
    first, second, third = report["samples"]
    assert first["sha256"] == third["sha256"] != second["sha256"]
    assert all(row["offset_ms"] is None for row in (first, second, third))
    assert second["change_from_previous"]["frame_changed"]
    assert third["change_from_previous"]["frame_changed"]
    assert second["change_from_previous"]["decoded_rgb_changed"]
    assert third["change_from_previous"]["decoded_rgb_changed"]
    assert first["candidate"]["status"] == third["candidate"]["status"] == "ambiguous"
    assert first["candidate"]["match"] is third["candidate"]["match"] is None
    assert second["candidate"]["status"] in ("perceptual", "exact")
    assert second["candidate"]["match"]["session"] == session
    assert all(row["candidate"]["authority"] == "descriptive_only" for row in (first, second, third))
    assert all(report[k] is False for k in (
        "capture_verified", "action_alignment", "dispatch_authority", "causal", "reward_inferred", "promotion",
    ))
    assert _database_contents(profile) == before


def _chunk(kind, body):
    return pack(">I", len(body)) + kind + body + pack(">I", crc32(kind + body))


def _idat(color, size, mode="RGBA"):
    with BytesIO() as raw:
        Image.new(mode, size, color).save(raw, format="PNG")
        png = raw.getvalue()
    pos = 8
    while pos < len(png):
        size, kind = unpack(">I4s", png[pos:pos + 8])
        if kind == b"IDAT":
            return png[pos + 8:pos + 8 + size]
        pos += 12 + size
    raise AssertionError("Fixture PNG needs IDAT")


def test_decodes_cropped_frames_in_order_with_previous_disposal():
    data = b"".join([
        b"\x89PNG\r\n\x1a\n",
        _chunk(b"IHDR", pack(">IIBBBBB", 3, 1, 8, 6, 0, 0, 0)),
        _chunk(b"acTL", pack(">II", 3, 0)),
        _chunk(b"fcTL", pack(">IIIIIHHBB", 0, 3, 1, 0, 0, 1, 10, 0, 0)),
        _chunk(b"IDAT", _idat("white", (3, 1))),
        _chunk(b"fcTL", pack(">IIIIIHHBB", 1, 1, 1, 0, 0, 1, 10, 2, 0)),
        _chunk(b"fdAT", pack(">I", 2) + _idat("red", (1, 1))),
        _chunk(b"fcTL", pack(">IIIIIHHBB", 3, 1, 1, 2, 0, 1, 10, 0, 0)),
        _chunk(b"fdAT", pack(">I", 4) + _idat("blue", (1, 1))),
        _chunk(b"IEND", b""),
    ])
    canvas, count = _discovery_apng.inspect_apng(data, max_frames=64, max_pixels=48 * 1024 * 1024)
    decoded = []
    for png, offset in _discovery_apng.decode_frames(data, canvas=canvas, count=count):
        with Image.open(BytesIO(png)) as image:
            decoded.append([image.getpixel((x, 0)) for x in range(3)])
        assert offset is None
    white, red, blue = (255, 255, 255), (255, 0, 0), (0, 0, 255)
    assert decoded == [[white, white, white], [red, white, white], [white, white, blue]]


def test_rejects_bad_last_checksum_without_returning_a_partial_report(tmp_path):
    profile, session, clip = _indexed_clip(tmp_path)
    raw = bytearray(clip.read_bytes())
    raw[-1] ^= 1
    clip.write_bytes(raw)
    result = _cli(profile, session, clip)
    assert result.returncode == 2 and not result.stdout
    assert "checksum mismatch" in result.stderr


@pytest.mark.parametrize("kind, message", [
    ("poster", "separate poster"), ("text", "extra metadata"), ("transparent", "opaque displayed canvas"),
    ("wrong_size", "does not match"), ("static", "misordered APNG"),
])
def test_refuses_unsupported_animation_variants_and_scope(tmp_path, kind, message):
    profile, session, clip = _indexed_clip(tmp_path)
    size = (21 if kind == "wrong_size" else 20, 20)
    first, second = [Image.new("RGBA", size, c) for c in ("white", "red")]
    options = {}
    frames = [first, second]
    if kind == "poster":
        frames.append(Image.new("RGBA", size, "blue"))
        options["default_image"] = True
    if kind == "text":
        info = PngImagePlugin.PngInfo()
        info.add_text("Description", "Metadata is not required for replay.", zip=True)
        options["pnginfo"] = info
    if kind == "transparent":
        second.putpixel((0, 0), (0, 0, 0, 0))
    if kind == "static":
        frames = [first]
    _write_apng(clip, frames, **options)
    with pytest.raises(ValueError, match=message):
        discovery_clip.replay_apng(profile.root, session, clip)


def test_refuses_file_frame_chunk_and_pixel_budgets_before_decoding(tmp_path, monkeypatch):
    profile, session, clip = _indexed_clip(tmp_path)

    def decode(*args, **kwargs):
        pytest.fail("No frame may be decoded before budget validation")

    monkeypatch.setattr(discovery_clip, "decode_frames", decode)
    for module, name, limit, message in (
        (discovery_clip, "MAX_APNG_BYTES", clip.stat().st_size - 1, "encoded byte budget"),
        (discovery_clip, "MAX_SAMPLES", 2, "frame count outside"),
        (_discovery_apng, "MAX_APNG_CHUNKS", 3, "chunk budget"),
        (discovery_clip, "MAX_CLIP_PIXELS", 20 * 20 * 3 - 1, "decoded pixel budget"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, limit)
            with pytest.raises(ValueError, match=message):
                discovery_clip.replay_apng(profile.root, session, clip)


def test_apng_input_retains_pinned_no_follow_and_regular_file_guards(tmp_path, monkeypatch):
    profile, session, clip = _indexed_clip(tmp_path)
    actual = clip.rename(clip.with_name("actual.apng"))
    original_open = discovery_clip._open

    def replace(name, flags, *, dir_fd=None):
        if name == clip.name and dir_fd is not None:
            clip.symlink_to(actual)
        return original_open(name, flags, dir_fd=dir_fd)

    with monkeypatch.context() as patch:
        patch.setattr(discovery_clip, "_open", replace)
        with pytest.raises(OSError) as exc:
            discovery_clip.replay_apng(profile.root, session, clip)
        assert exc.value.errno == errno.ELOOP
    clip.unlink()
    os.mkfifo(clip)
    result = _cli(profile, session, clip)
    assert result.returncode == 2 and not result.stdout
    assert "regular files" in result.stderr


def _change_first_fdat(raw, replace):
    # Rebuild the outer checksum so the regression reaches zlib validation.
    pos = 8
    while pos < len(raw):
        length, kind = unpack(">I4s", raw[pos:pos + 8])
        end = pos + 8 + length
        if kind == b"fdAT":
            body = raw[pos + 8:end]
            return raw[:pos] + _chunk(kind, body[:4] + replace(body[4:])) + raw[end + 4:]
        pos = end + 4
    raise AssertionError("Fixture APNG needs fdAT")


@pytest.mark.parametrize("replace, message", [
    (lambda data: data[:-5], "Incomplete compressed APNG"),
    (lambda data: data + b"extra", "Trailing compressed APNG"),
    (lambda data: data + compress(b"second stream"), "Trailing compressed APNG"),
    (lambda data: compress(bytes(64 * 1024)), "beyond its scanline budget"),
])
def test_preflights_every_compressed_frame_stream(tmp_path, monkeypatch, replace, message):
    profile, session, clip = _indexed_clip(tmp_path)
    clip.write_bytes(_change_first_fdat(clip.read_bytes(), replace))

    def decode(*args, **kwargs):
        pytest.fail("Invalid compressed stream reached the image decoder")

    monkeypatch.setattr(discovery_clip, "decode_frames", decode)
    with pytest.raises(ValueError, match=message):
        discovery_clip.replay_apng(profile.root, session, clip)


def test_refuses_rgba_over_instead_of_miscompositing(tmp_path):
    profile, session, clip = _indexed_clip(tmp_path)
    white = Image.new("RGBA", (20, 20), "white")
    over = Image.new("RGBA", (20, 20), (255, 0, 0, 128))
    _write_apng(clip, [white, over], blend=[0, 1])
    result = _cli(profile, session, clip)
    assert result.returncode == 2 and not result.stdout
    assert "RGBA APNG requires SOURCE blending" in result.stderr


def test_preflight_supports_a_zlib_stream_split_across_chunks():
    payload = _idat("red", (1, 1))
    data = b"".join([
        b"\x89PNG\r\n\x1a\n",
        _chunk(b"IHDR", pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)),
        _chunk(b"acTL", pack(">II", 2, 0)),
        _chunk(b"fcTL", pack(">IIIIIHHBB", 0, 1, 1, 0, 0, 1, 10, 0, 0)),
        _chunk(b"IDAT", payload[:1]),
        _chunk(b"IDAT", payload[1:-2]),
        _chunk(b"IDAT", payload[-2:]),
        _chunk(b"fcTL", pack(">IIIIIHHBB", 1, 1, 1, 0, 0, 1, 10, 0, 0)),
        _chunk(b"fdAT", pack(">I", 2) + payload[:5]),
        _chunk(b"fdAT", pack(">I", 3) + payload[5:]),
        _chunk(b"IEND", b""),
    ])
    assert _discovery_apng.inspect_apng(data, max_frames=64, max_pixels=2) == ((1, 1), 2)
    assert len(list(_discovery_apng.decode_frames(data, canvas=(1, 1), count=2))) == 2


@pytest.mark.parametrize("color_type, mode, first_disposal", [
    (2, "RGB", 1),   # BACKGROUND cannot be represented in Pillow's RGB canvas.
    (2, "RGB", 2),   # First PREVIOUS means BACKGROUND under the APNG spec.
    (6, "RGBA", 2),  # Keep first-frame PREVIOUS outside the supported subset.
])
def test_refuses_disposal_that_could_invent_opaque_black(color_type, mode, first_disposal):
    clip = b"".join([
        b"\x89PNG\r\n\x1a\n",
        _chunk(b"IHDR", pack(">IIBBBBB", 3, 1, 8, color_type, 0, 0, 0)),
        _chunk(b"acTL", pack(">II", 2, 0)),
        _chunk(b"fcTL", pack(">IIIIIHHBB", 0, 3, 1, 0, 0, 1, 10, first_disposal, 0)),
        _chunk(b"IDAT", _idat("white", (3, 1), mode)),
        _chunk(b"fcTL", pack(">IIIIIHHBB", 1, 1, 1, 2, 0, 1, 10, 0, 0)),
        _chunk(b"fdAT", pack(">I", 2) + _idat("red", (1, 1), mode)),
        _chunk(b"IEND", b""),
    ])
    with pytest.raises(ValueError, match="Unsupported APNG disposal"):
        _discovery_apng.inspect_apng(clip, max_frames=64, max_pixels=6)
