"""Rebuildable local discovery-state candidates. Never authorizes input."""
from contextlib import closing
from collections import deque
from hashlib import sha256
from pathlib import Path
from io import BytesIO
import json
import re
import sqlite3
from struct import Struct

from PIL import Image

from .core import MAX_FRAME_BYTES
from .discovery_evidence import ID, MAX_IMPORT_BYTES, _member, _read_recording
from .storage import canonical

VERSION = "discovery-dhash-rgb-v1"
DIGEST = re.compile(r"[0-9a-f]{64}")
MAX_STATES = 100_000
MAX_CANDIDATES = 64
MAX_HAMMING = 3
MAX_RGB_DISTANCE = 8 * 8 * 3 * 9
ORIGIN = "0" * 64

# Optional exact RGB comparison only. This never narrows legacy PNG lookup.
_MAX_RGB_PNG_CHUNKS = 4096
_PNG_HEADER = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"
_PNG_END = b"\0\0\0\0IEND\xaeB`\x82"
_PNG_CHUNK_HEADER = Struct(">I4s")
_PNG_CHUNK_NAME = re.compile(rb"[A-Za-z]{2}[A-Z][A-Za-z]")
_PNG_RGB_DEPTHS = {0: (1, 2, 4, 8), 2: (8,), 3: (1, 2, 4, 8), 4: (8,), 6: (8,)}


def _hash(value):
    return sha256(canonical(value).encode()).hexdigest()


def fingerprint(image):
    """Pairs of adjacent luminance pixels plus coarse spatial RGB verification."""
    with image.convert("RGB") as color:
        return _rgb_fingerprint(color)


def _rgb_fingerprint(color):
    small = color.resize((9, 8), Image.Resampling.BOX).convert("L").tobytes()
    bits = 0
    for y in range(8):
        for x in range(8):
            i = y * 9 + x
            bits = (bits << 1) | (small[i] > small[i + 1])
    return bits, color.resize((8, 8), Image.Resampling.BOX).tobytes()


def _bands(bits):
    return [(bits >> (16 * i)) & 0xFFFF for i in range(4)]


def _schema(db):
    # Execute separately to preserve the caller's SQLite transaction.
    db.execute("""CREATE TABLE IF NOT EXISTS discovery_state_v1(
        scope TEXT NOT NULL, exact TEXT NOT NULL, context TEXT NOT NULL,
        signature TEXT NOT NULL, rgb BLOB NOT NULL,
        b0 INTEGER NOT NULL, b1 INTEGER NOT NULL, b2 INTEGER NOT NULL, b3 INTEGER NOT NULL,
        session TEXT NOT NULL, ordinal INTEGER NOT NULL,
        PRIMARY KEY(scope,exact,context)) WITHOUT ROWID""")
    for band in range(4):
        db.execute(f"""CREATE INDEX IF NOT EXISTS discovery_state_band{band}_v1
            ON discovery_state_v1(scope,b{band},context)""")
    db.execute("""CREATE TABLE IF NOT EXISTS discovery_state_session_v1(
        session TEXT PRIMARY KEY, evidence TEXT NOT NULL) WITHOUT ROWID""")


def _row(scope, exact, context, features, session, ordinal):
    bits, rgb = features
    return (scope, exact, context, f"{bits:016x}", rgb, *_bands(bits), session, ordinal)


def _insert(db, rows):
    db.executemany("INSERT OR IGNORE INTO discovery_state_v1 VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)


def _lookup(db, scope, exact, features, context=None):
    if context is not None and (type(context) is not str or not DIGEST.fullmatch(context)):
        raise ValueError("Invalid visual-state context")
    where = "" if context is None else " AND context=?"
    tail = () if context is None else (context,)
    rows = db.execute("""SELECT exact,context,session,ordinal FROM discovery_state_v1
        WHERE scope=? AND exact=?""" + where + " LIMIT 2", (scope, exact, *tail)).fetchall()

    def result(status, matches=()):
        match = matches[0] if len(matches) == 1 else None
        return dict(status=status, match=None if match is None else
                    dict(zip(("sha256", "context", "session", "ordinal"), match)),
                    authority="descriptive_only")

    if rows:
        return result("exact", rows) if len(rows) == 1 else result("ambiguous")

    bits, rgb = features
    candidates = {}
    # At Hamming <=3 at least one of the four 16-bit bands is unchanged.
    # Refuse overflow rather than declaring a false unique match after truncation.
    for band, value in enumerate(_bands(bits)):
        cursor = db.execute(f"""SELECT exact,context,session,ordinal,signature,rgb
            FROM discovery_state_v1 INDEXED BY discovery_state_band{band}_v1 WHERE scope=? AND b{band}=?""" + where + " LIMIT ?",
            (scope, value, *tail, MAX_CANDIDATES + 1))
        for row in cursor:
            candidates[row[:2]] = row
            if len(candidates) > MAX_CANDIDATES:
                return result("candidate_budget")
    matches = []
    for *identity, sig, pixels in candidates.values():
        if type(pixels) is not bytes or len(pixels) != len(rgb) or len(sig) != 16:
            raise ValueError("Invalid indexed visual features; rebuild the index")
        if ((bits ^ int(sig, 16)).bit_count() <= MAX_HAMMING and
                sum(abs(a - b) for a, b in zip(rgb, pixels)) <= MAX_RGB_DISTANCE):
            matches.append(identity)
    if len(matches) > 1:
        return result("ambiguous")
    return result("perceptual", matches) if matches else result("unknown")


def _connect(root, *, write=False):
    uri = _member(root, "knowledge.sqlite3").as_uri()
    return sqlite3.connect(uri + ("?mode=rw" if write else "?mode=ro"), uri=True, timeout=10)


def _evidence(db, session):
    if type(session) is not str or not ID.fullmatch(session):
        raise ValueError("Invalid discovery session identifier")
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='discovery_recordings_v1'").fetchone():
        raise ValueError("Import discovery evidence before indexing")
    row = db.execute("""SELECT CASE WHEN length(CAST(evidence AS BLOB)) <= ? THEN evidence END
        FROM discovery_recordings_v1 WHERE session=?""", (MAX_IMPORT_BYTES, session)).fetchone()
    if not row or type(row[0]) is not str:
        raise ValueError("Missing or oversized discovery evidence")
    return row[0]


def _has_current_receipt(db, session, digest):
    """Match the exact index marker in SQLite without returning its stored value."""
    return db.execute("""SELECT 1 FROM discovery_state_session_v1
        WHERE session=? AND typeof(evidence)='text'
          AND length(CAST(evidence AS BLOB))=64 AND evidence COLLATE BINARY=?""",
        (session, digest)).fetchone() is not None


def _contexts(body):
    """Attach the preceding action and observation to each frame reference."""
    initial = body["initial"]["sha256"]
    yield initial, ORIGIN
    history = ORIGIN
    trail = deque(maxlen=2)
    for action in body["actions"]:
        frames = action["frames"]
        before = frames[0]["sha256"]
        yield before, history
        trail.append([before, action["action"]])
        history = _hash(list(trail))
        for frame in frames[1:]:
            yield frame["sha256"], history


def index_session(root, session):
    """Revalidate the imported source before atomically indexing its states."""
    root = Path(root).resolve()
    with closing(_connect(root)) as source:
        raw = _evidence(source, session)
    body = json.loads(raw)
    features = {}

    def on_frame(digest, image):
        features[digest] = fingerprint(image)

    verified, _ = _read_recording(root, session, body["scope"]["game"], on_frame=on_frame)
    if canonical(verified) != raw:
        raise ValueError("Source recording differs from imported discovery evidence")
    scope = _hash([VERSION, body["scope"]])
    rows = (_row(scope, digest, context, features[digest], session, ordinal)
            for ordinal, (digest, context) in enumerate(_contexts(body)))
    with closing(_connect(root, write=True)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if _evidence(db, session) != raw:
            raise ValueError("Imported evidence changed during indexing")
        _schema(db)
        digest = sha256(raw.encode()).hexdigest()
        prior = db.execute("SELECT evidence FROM discovery_state_session_v1 WHERE session=?", (session,)).fetchone()
        if prior and prior[0] != digest:
            raise ValueError("Indexed evidence changed; rebuild the index")
        if prior:
            return dict(status="already_indexed", scope=scope, inserted=0, evidence_sha256=digest)
        before = db.total_changes
        _insert(db, rows)
        inserted = db.total_changes - before
        if db.execute("SELECT COUNT(*) FROM discovery_state_v1").fetchone()[0] > MAX_STATES:
            raise ValueError("Discovery state capacity reached; nothing was evicted")
        db.execute("INSERT INTO discovery_state_session_v1 VALUES (?,?)", (session, digest))
    return dict(status="indexed", scope=scope, inserted=inserted, evidence_sha256=digest)


def _query_scope(db, session):
    raw = _evidence(db, session)
    body = json.loads(raw)
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='discovery_state_session_v1'").fetchone():
        raise ValueError("Index the discovery session before querying")
    expected = sha256(raw.encode()).hexdigest()
    if db.execute("SELECT evidence FROM discovery_state_session_v1 WHERE session=?", (session,)).fetchone() != (expected,):
        raise ValueError("Index the current discovery evidence before querying")
    return _hash([VERSION, body["scope"]]), body["scope"]["image_size"]


def _comparable_png(png):
    # Clip replay already checks PNG checksums with Pillow. This header-only
    # walk establishes one supported, unambiguous layout through the end.
    # Do not rely on Pillow's mode: a 16-bit decoder can expose 8-bit channels,
    # and a duplicate IHDR can override the first before pixels are decoded.
    if len(png) < 45 or not png.startswith(_PNG_HEADER) or not png.endswith(_PNG_END):
        return False
    depth, color_type, compression, filtering, interlace = png[24:29]
    if depth not in _PNG_RGB_DEPTHS.get(color_type, ()) or compression or filtering or interlace > 1:
        return False

    position = 33  # past the 8-byte signature and fixed-size IHDR chunk
    palette = data = past_data = False
    for _ in range(_MAX_RGB_PNG_CHUNKS - 1):
        if len(png) - position < 12:
            return False
        length, kind = _PNG_CHUNK_HEADER.unpack_from(png, position)
        position += 12 + length  # skip the chunk body and CRC without copying
        if position > len(png) or not _PNG_CHUNK_NAME.fullmatch(kind):
            return False
        if kind == b"IDAT":
            if past_data or (color_type == 3 and not palette):
                return False
            data = True
        elif kind == b"IEND":
            return data and length == 0 and position == len(png)
        elif kind == b"PLTE":
            if (data or palette or color_type in (0, 4) or not 1 <= length <= 768 or length % 3
                    or (color_type == 3 and length // 3 > (1 << depth))):
                return False
            palette = True
        elif kind[:1].isupper() or kind in (b"tRNS", b"acTL", b"fcTL", b"fdAT"):
            # Reject other critical chunks (including a second IHDR), any
            # declared transparency, and non-static image framing.
            return False
        elif data:
            past_data = True
    return False


def _opaque_png(image):
    if "transparency" in image.info:
        return False
    if "A" in image.getbands():
        with image.getchannel("A") as alpha:
            return alpha.getextrema() == (255, 255)
    return True


def _lookup_png(db, scope, image_size, png, context=None, *, include_rgb_digest=False, on_opaque_rgb=None):
    if type(png) is not bytes or not 1 <= len(png) <= MAX_FRAME_BYTES:
        raise ValueError("Unusable query PNG size")
    with Image.open(BytesIO(png), formats=["PNG"]) as image:
        if (list(image.size) != image_size or not 1 <= image.width <= 1280 or
                not 1 <= image.height <= 960 or getattr(image, "is_animated", False)):
            raise ValueError("Query PNG does not match the capture scope")
        rgb_digest = rgb = None
        if (include_rgb_digest or on_opaque_rgb is not None) and _comparable_png(png):
            # We can compare an opaque frame without guessing the backdrop.
            with image.convert("RGB") as color:
                features = _rgb_fingerprint(color)
                if _opaque_png(image):
                    rgb = color.tobytes()
                    if include_rgb_digest:
                        rgb_digest = sha256(rgb).digest()
        else:
            features = fingerprint(image)
    if on_opaque_rgb is not None:
        on_opaque_rgb(rgb)
    candidate = _lookup(db, scope, sha256(png).hexdigest(), features, context)
    return (candidate, rgb_digest) if include_rgb_digest else candidate


def query_image(root, session, png, *, context=None):
    """Use an indexed session to select the exact profile/game/capture scope."""
    if type(png) is not bytes or not 1 <= len(png) <= MAX_FRAME_BYTES:
        raise ValueError("Unusable query PNG size")
    root = Path(root).resolve()
    with closing(_connect(root)) as db:
        db.execute("BEGIN")
        scope, image_size = _query_scope(db, session)
        return _lookup_png(db, scope, image_size, png, context)
