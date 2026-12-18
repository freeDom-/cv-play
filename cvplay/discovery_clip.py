"""Read-only replay of externally supplied ordered PNGs against a discovery index."""
import argparse
from collections import Counter
from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import re
import sqlite3

from PIL import Image

from .core import MAX_FRAME_BYTES, Observation
from .discovery_evidence import _member
from .discovery_states import _connect, _lookup_png, _query_scope
from .perception import LocalPerception
from .temporal import changes

MAX_MANIFEST_BYTES = 16 * 1024
MAX_SAMPLES = 64
MAX_CLIP_BYTES = 32 * 1024 * 1024
MAX_CLIP_PIXELS = 48 * 1024 * 1024
MAX_OFFSET_MS = 60 * 60 * 1000
_FILENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}\.png")


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate key in clip manifest")
        result[key] = value
    return result


def _manifest(path):
    path = Path(path)
    parent = path.parent.resolve()
    with _member(parent, path.name).open("rb") as handle:
        raw = handle.read(MAX_MANIFEST_BYTES + 1)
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
    return parent, manifest["source"], timed, samples


def replay_clip(root, session, manifest):
    """Read candidate matches and adjacent scene differences, never learning them."""
    parent, source, timed, samples = _manifest(manifest)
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
        if not (1 <= w <= 1280 and 1 <= h <= 960) or w * h * len(samples) > MAX_CLIP_PIXELS:
            raise ValueError("Clip exceeds decoded pixel budget")
        for ordinal, (filename, offset) in enumerate(samples):
            limit = min(MAX_FRAME_BYTES, remaining)
            with _member(parent, filename).open("rb") as handle:
                png = handle.read(limit + 1)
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
    return dict(schema_version=1, source=source, scope_session=session,
                clock="user_supplied_relative_ms" if timed else "order_only",
                capture_verified=False, action_alignment=False, dispatch_authority=False,
                reward_inferred=False, causal=False, promotion=False,
                candidate_counts=dict(Counter(row["candidate"]["status"] for row in rows)), samples=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--session", required=True)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args(argv)
    try:
        report = replay_clip(args.profile, args.session, args.manifest)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
