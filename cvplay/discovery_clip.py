"""Read-only replay of ordered PNGs or a short APNG against a discovery index."""
import argparse
from collections import Counter
from contextlib import closing, contextmanager
from hashlib import sha256
from io import BytesIO
import json
import os
from os import open as _open
from pathlib import Path
import re
import sqlite3
import stat

from PIL import Image

from ._discovery_apng import MAX_APNG_BYTES, decode_frames, inspect_apng
from .core import MAX_FRAME_BYTES, Observation
from .discovery_states import _connect, _lookup_png, _query_scope
from .perception import LocalPerception
from .temporal import changes

MAX_MANIFEST_BYTES = 16 * 1024
MAX_SAMPLES = 64
MAX_CLIP_BYTES = 32 * 1024 * 1024
MAX_CLIP_PIXELS = 48 * 1024 * 1024
MAX_OFFSET_MS = 60 * 60 * 1000
_FILENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}\.png")
_SECURE_OPEN = (
    os.open in os.supports_dir_fd
    and all(hasattr(os, flag) for flag in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK"))
)


@contextmanager
def _clip_directory(path):
    if not _SECURE_OPEN:
        raise ValueError("Clip replay requires safe no-follow directory-relative file opens on this platform")
    path = Path(path).absolute()
    if any(part == ".." for part in path.parts) or not path.name:
        raise ValueError("Use a clip manifest path without parent traversals")

    # Open every directory component relative to its already-open parent.
    # After the walk, the manifest and all PNGs use the same pinned directory,
    # even if its pathname changes while the clip is being read.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = _open(path.anchor, flags)
    try:
        for part in path.parent.parts[1:]:
            next_fd = _open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        yield fd, path.name
    finally:
        os.close(fd)


def _read_member(parent_fd, name, maximum):
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Use a single clip filename beside the manifest")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = _open(name, flags, dir_fd=parent_fd)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Clip members must be regular files")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            return handle.read(maximum + 1)
    finally:
        os.close(fd)


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate key in clip manifest")
        result[key] = value
    return result


def _manifest(raw):
    if len(raw) > MAX_MANIFEST_BYTES:
        raise ValueError("Clip manifest exceeds byte budget")
    try:
        manifest = json.loads(raw, object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError("Clip manifest nesting exceeds budget") from exc
    if (type(manifest) is not dict or set(manifest) != {"schema_version", "source", "samples"} or
            type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1 or
            manifest["source"] not in ("screenshots", "video_keyframes") or
            type(manifest["samples"]) is not list or not 1 <= len(manifest["samples"]) <= MAX_SAMPLES):
        raise ValueError("Invalid ordered PNG clip manifest")
    previous, timed = -1, None
    samples = []
    for row in manifest["samples"]:
        if (type(row) is not dict or set(row) not in ({"file"}, {"file", "offset_ms"}) or
                type(row["file"]) is not str or not _FILENAME.fullmatch(row["file"])):
            raise ValueError("Use simple PNG filenames beside the clip manifest")
        has_time = "offset_ms" in row
        if timed is None:
            timed = has_time
        offset = row.get("offset_ms")
        if (timed != has_time or (has_time and (
                type(offset) is not int or not previous < offset <= MAX_OFFSET_MS or
                (previous == -1 and offset != 0)))):
            raise ValueError("Give all or no offsets; offsets must start at zero and strictly increase")
        if has_time:
            previous = offset
        samples.append((row["file"], offset))
    return manifest["source"], timed, samples


def replay_clip(root, session, manifest):
    """Read candidate matches and adjacent scene differences, never learning them."""
    with _clip_directory(manifest) as (parent_fd, name):
        source, timed, samples = _manifest(_read_member(parent_fd, name, MAX_MANIFEST_BYTES))

        def frames(_image_size):
            remaining = MAX_CLIP_BYTES
            for filename, offset in samples:
                limit = min(MAX_FRAME_BYTES, remaining)
                png = _read_member(parent_fd, filename, limit)
                remaining -= len(png)
                yield png, offset

        return _replay_samples(root, session, source, timed, len(samples), frames)


def replay_apng(root, session, path):
    """Decode one local APNG in presentation order for candidate lookup only."""
    with _clip_directory(path) as (parent_fd, name):
        raw = _read_member(parent_fd, name, MAX_APNG_BYTES)
    if len(raw) > MAX_APNG_BYTES:
        raise ValueError("APNG exceeds encoded byte budget")
    canvas, count = inspect_apng(raw, max_frames=MAX_SAMPLES, max_pixels=MAX_CLIP_PIXELS)

    def frames(image_size):
        if list(canvas) != image_size:
            raise ValueError("APNG canvas does not match the discovery image size")
        yield from decode_frames(raw, canvas=canvas, count=count)

    report = _replay_samples(root, session, "animated_png", False, count, frames)
    return dict(report, container_sha256=sha256(raw).hexdigest(),
                sample_digest="derived_static_rgb_png_sha256")


def _replay_samples(root, session, source, timed, count, frames):
    root = Path(root).resolve()
    detector = LocalPerception()
    previous = None
    remaining = MAX_CLIP_BYTES
    rows = []
    with closing(_connect(root)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        scope, image_size = _query_scope(db, session)
        w, h = image_size
        if not (1 <= w <= 1280 and 1 <= h <= 960) or w * h * count > MAX_CLIP_PIXELS:
            raise ValueError("Clip exceeds decoded pixel budget")
        with closing(frames(image_size)) as items:
            for ordinal, (png, offset) in enumerate(items):
                if ordinal >= count:
                    raise ValueError("Clip frame count changed during replay")
                limit = min(MAX_FRAME_BYTES, remaining)
                if not 1 <= len(png) <= limit:
                    raise ValueError("Clip frame exceeds encoded byte budget or is empty")
                remaining -= len(png)
                try:
                    # Read only PNG headers before checking dimensions and frame count.
                    with Image.open(BytesIO(png), formats=["PNG"]) as frame:
                        if list(frame.size) != image_size or getattr(frame, "is_animated", False):
                            raise ValueError("Clip frame does not match the discovery image size or is animated")
                        frame.verify()
                    candidate = _lookup_png(db, scope, image_size, png)
                    # No captured-at claim is made. LocalPerception only uses pixels.
                    scene = detector.perceive(Observation(png, 0.0))
                except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
                    raise ValueError(f"Invalid PNG at clip sample {ordinal}") from exc
                rows.append(dict(ordinal=ordinal, offset_ms=offset, sha256=scene.frame,
                                 candidate=candidate,
                                 change_from_previous=None if previous is None else changes(previous, scene)))
                previous = scene
        if len(rows) != count:
            raise ValueError("Clip frame count changed during replay")
    return dict(schema_version=1, source=source, scope_session=session,
                clock="user_supplied_relative_ms" if timed else "order_only",
                capture_verified=False, action_alignment=False, dispatch_authority=False,
                reward_inferred=False, causal=False, promotion=False,
                candidate_counts=dict(Counter(row["candidate"]["status"] for row in rows)), samples=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--session", required=True)
    parser.add_argument("--apng", action="store_true", help="decode one short local APNG, with order but no clock")
    parser.add_argument("input", type=Path, help="PNG manifest, or animated PNG with --apng")
    args = parser.parse_args(argv)
    try:
        replay = replay_apng if args.apng else replay_clip
        report = replay(args.profile, args.session, args.input)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
