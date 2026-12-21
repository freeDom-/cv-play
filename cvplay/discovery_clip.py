"""Read-only replay of ordered PNGs, a numbered export or a short APNG."""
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
_NUMBERED_FILENAME = re.compile(r"frame-[0-9]{3}\.png")
_SECURE_OPEN = (
    os.open in os.supports_dir_fd
    and all(hasattr(os, flag) for flag in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK"))
)
_SECURE_SCAN = os.scandir in os.supports_fd


def _absolute_clip_path(path):
    path = Path(path).absolute()
    if any(part == ".." for part in path.parts) or not path.name:
        raise ValueError("Use a clip path without parent traversals")
    return path


@contextmanager
def _pinned_directory(path):
    if not _SECURE_OPEN:
        raise ValueError("Clip replay requires safe no-follow directory-relative file opens on this platform")

    # Open every directory component relative to its already-open parent.
    # After the walk, inventory and reads use the same pinned directory,
    # even if its pathname changes while the clip is being read.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = _open(path.anchor, flags)
    try:
        for part in path.parts[1:]:
            next_fd = _open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _clip_directory(path):
    path = _absolute_clip_path(path)
    with _pinned_directory(path.parent) as fd:
        yield fd, path.name


@contextmanager
def _regular_member(parent_fd, name):
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Use a single clip filename beside the manifest")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = _open(name, flags, dir_fd=parent_fd)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Clip members must be regular files")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            yield handle
    finally:
        os.close(fd)


def _read_member(parent_fd, name, maximum):
    with _regular_member(parent_fd, name) as handle:
        return handle.read(maximum + 1)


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


def _replay_png_members(root, session, parent_fd, source, timed, samples, history):
    def frames(_image_size):
        remaining = MAX_CLIP_BYTES
        for filename, offset in samples:
            limit = min(MAX_FRAME_BYTES, remaining)
            png = _read_member(parent_fd, filename, limit)
            remaining -= len(png)
            yield png, offset

    return _replay_samples(root, session, source, timed, len(samples), frames, history)


def replay_clip(root, session, manifest, *, history=None):
    """Read candidate matches and adjacent scene differences, never learning them."""
    with _clip_directory(manifest) as (parent_fd, name):
        source, timed, samples = _manifest(_read_member(parent_fd, name, MAX_MANIFEST_BYTES))
        return _replay_png_members(root, session, parent_fd, source, timed, samples, history)


def _numbered_names(parent_fd):
    found = set()
    with os.scandir(parent_fd) as entries:
        for count, entry in enumerate(entries, start=1):
            # Stop after at most MAX_SAMPLES + 1 directory entries. Do not stat
            # or open entries here; every selected file is checked at its open.
            if count > MAX_SAMPLES:
                raise ValueError("Numbered export exceeds frame count budget")
            if not _NUMBERED_FILENAME.fullmatch(entry.name) or entry.name in found:
                raise ValueError("Use a directory containing only numbered frame-NNN.png files")
            found.add(entry.name)
    expected = tuple(f"frame-{index:03d}.png" for index in range(1, len(found) + 1))
    if not expected or found != set(expected):
        raise ValueError("Numbered frames must be contiguous and start at frame-001.png")
    return expected


def replay_numbered_frames(root, session, directory, *, history=None):
    """Replay a dedicated numbered PNG directory in order, without a clock."""
    if not _SECURE_SCAN:
        raise ValueError("Numbered export replay requires safe directory-descriptor scanning on this platform")
    with _pinned_directory(_absolute_clip_path(directory)) as fd:
        samples = tuple((name, None) for name in _numbered_names(fd))
        return _replay_png_members(root, session, fd, "numbered_png", False, samples, history)


def replay_apng(root, session, path, *, history=None):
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

    report = _replay_samples(root, session, "animated_png", False, count, frames, history)
    return dict(report, container_sha256=sha256(raw).hexdigest(),
                sample_digest="derived_static_rgb_png_sha256")


def _replay_samples(root, session, source, timed, count, frames, history):
    root = Path(root).resolve()
    detector = LocalPerception()
    previous = None
    previous_rgb = None
    remaining = MAX_CLIP_BYTES
    rows = []
    history_report, observed_rgb = None, []
    if history is not None:
        from .discovery_clip_history import MAX_BASELINE_FRAMES, ClipHistory, compare_history, history_scope
        if type(history) is not ClipHistory:
            raise ValueError("Invalid historical clip selection")
        if history.compare_screenshot_baseline:
            if not 2 <= count <= MAX_BASELINE_FRAMES:
                raise ValueError("Screenshot baseline comparison requires 2–8 ordered frames")
        elif count != 2:
            raise ValueError("Historical clip comparison requires exactly two ordered frames")
    with closing(_connect(root)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        scope, image_size = _query_scope(db, session) if history is None else history_scope(db, session)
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
                    candidate, rgb_digest = _lookup_png(db, scope, image_size, png, include_rgb_digest=True,
                                                          on_opaque_rgb=observed_rgb.append if history else None)
                    # No captured-at claim is made. LocalPerception only uses pixels.
                    scene = detector.perceive(Observation(png, 0.0))
                except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
                    raise ValueError(f"Invalid PNG at clip sample {ordinal}") from exc
                difference = None
                if previous is not None:
                    rgb_changed = (None if previous_rgb is None or rgb_digest is None else
                                   previous_rgb != rgb_digest)
                    difference = dict(changes(previous, scene), decoded_rgb_changed=rgb_changed)
                rows.append(dict(ordinal=ordinal, offset_ms=offset, sha256=scene.frame,
                                 candidate=candidate, change_from_previous=difference))
                previous, previous_rgb = scene, rgb_digest
        if len(rows) != count:
            raise ValueError("Clip frame count changed during replay")
        if history is not None:
            history_report = compare_history(db, scope, history, observed_rgb)
    return dict(schema_version=1, source=source, scope_session=session,
                clock="user_supplied_relative_ms" if timed else "order_only",
                capture_verified=False, action_alignment=False, dispatch_authority=False,
                reward_inferred=False, causal=False, promotion=False,
                candidate_counts=dict(Counter(row["candidate"]["status"] for row in rows)), samples=rows,
                **({"historical_candidates": history_report} if history_report is not None else {}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--session", required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--apng", action="store_true", help="decode one short local APNG, with order but no clock")
    modes.add_argument("--numbered-frames", action="store_true",
                       help="replay a dedicated directory of contiguous frame-NNN.png exports, with order only")
    parser.add_argument("--history-reference", metavar="SESSION:EVIDENCE_SHA256", action="append",
                        help="include a pinned indexed source for optional two-frame historical comparison (1–4)")
    parser.add_argument("--raw-recordings-root", type=Path,
                        help="separately trusted raw sessions tree for historical comparison only")
    parser.add_argument("--compare-screenshot-baseline", action="store_true",
                        help="compare 2–8 ordered frames with the final screenshot in the same pinned references")
    parser.add_argument("input", type=Path, help="PNG manifest, animated PNG, or numbered PNG directory")
    args = parser.parse_args(argv)
    try:
        if args.apng:
            replay = replay_apng
        elif args.numbered_frames:
            replay = replay_numbered_frames
        else:
            replay = replay_clip
        options = {}
        if (args.history_reference is not None or args.raw_recordings_root is not None or
                args.compare_screenshot_baseline):
            from .discovery_clip_history import ClipHistory
            options["history"] = ClipHistory(args.raw_recordings_root, tuple(args.history_reference or ()),
                                             compare_screenshot_baseline=args.compare_screenshot_baseline)
        report = replay(args.profile, args.session, args.input, **options)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
