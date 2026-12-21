"""Pinned mixed-v2 replay for the exact built-in MovingPuzzle simulator."""
from contextlib import closing
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sqlite3
import stat
from tempfile import NamedTemporaryFile, TemporaryDirectory

from .hybrid import run_hybrid
from .live_learning import (
    DIGEST, MAX_EPISODE_ACTIONS, MIN_POSITIVE, SESSION, RegionLearner, _counts,
    _validate_context, _validate_rule,
)
from .live_learning_evaluation import _trace
from .mixed_live_context import MAX_CONTEXT_BYTES
from .moving import APPEARANCE_DOMAIN, MovingPuzzle
from .storage import Recording, canonical
from .strategy_bundle import _unique_pairs


GAME = "moving"
CAPS = MovingPuzzle.action_capabilities
VARIANT = "mixed-v2"
MAX_BYTES = 131_072
MAX_ROWS = 256
MAX_RULE_BYTES = 4096
MAX_SQL_VALUE_BYTES = 16_384
MAX_DB_BYTES = 64 * 1024 * 1024
PLAY_SECONDS, PLAY_MAX_ACTIONS, PLAY_MAX_AGE_MS = 10, 16, 1000
SCOPE = canonical(dict(game=GAME, backend="owned-offline-simulator", image_size=[320, 240],
                       encoder="mixed-reward-v2-context-v1", variant=VARIANT, capabilities=CAPS.describe()))
LEDGER_SCOPE = canonical(dict(version=2, game=GAME, capabilities=CAPS.describe()))


def _validated_rows(rows):
    if type(rows) not in (tuple, list) or not 1 <= len(rows) <= MAX_ROWS:
        raise ValueError("Invalid frozen mixed row budget")
    checked = []
    for row in rows:
        if type(row) not in (tuple, list) or len(row) != 4:
            raise ValueError("Invalid frozen mixed row")
        context, rule, reward, seed = row
        _validate_context(context, VARIANT)
        _validate_rule(rule, CAPS, VARIANT)
        if (type(seed) is not int or not 300000000 <= seed < 400000000
                or type(reward) not in (int, float) or not math.isfinite(reward) or abs(reward) > 1e6):
            raise ValueError("Invalid frozen mixed evidence value")
        checked.append((context, rule, reward, seed))
    counts, seeds = _counts(checked)
    qualified = set()
    for (context, rule), tally in counts.items():
        if len(seeds[context, rule]) >= MIN_POSITIVE and not tally["nonpositive"]:
            if context in qualified:
                raise ValueError("Ambiguous qualified frozen mixed context")
            qualified.add(context)
    if not qualified:
        raise ValueError("No qualified frozen mixed rule")
    return tuple(checked)


def _source_identity(path):
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = path.with_name(path.name + suffix)
        if sidecar.exists() or sidecar.is_symlink():
            raise ValueError("Close offline learning before exporting a quiescent profile")
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or not 1 <= info.st_size <= MAX_DB_BYTES:
        raise ValueError("Expected bounded existing local offline learning database")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _payload(rows):
    return canonical(dict(schema_version=1, scope=json.loads(SCOPE), rows=rows)).encode("utf-8")


def _appearance_payload(rows, provenance, coverage):
    return canonical(dict(schema_version=2, scope=dict(json.loads(SCOPE), appearance_domain=APPEARANCE_DOMAIN),
                          rows=rows, episodes=provenance, coverage=coverage)).encode("utf-8")


def _export_appearance(db):
    from .moving_appearance_scope import snapshot, validate
    rows, _, episodes, _ = snapshot(db)
    rows, episodes, coverage = validate(rows, episodes, frozen=True)
    data = _appearance_payload(rows, episodes, coverage)
    if len(data) > MAX_BYTES:
        raise ValueError("Frozen snapshot exceeds byte budget")
    return data


def _export_rows(db):
    """Project only bounded, typed values in this new export lane."""
    if db.execute("PRAGMA encoding").fetchone() != ("UTF-8",):
        raise ValueError("Frozen snapshot export requires a standard UTF-8 ledger")
    if db.execute("""
        SELECT count(*) FROM sqlite_master WHERE type='table'
        AND name COLLATE BINARY IN ('metadata','live_learning_episodes','live_learning_trials')
    """).fetchone() != (3,):
        raise ValueError("Expected the existing offline learning tables")
    bound = db.execute("""
        SELECT 1 FROM metadata WHERE typeof(key)='text' AND key COLLATE BINARY=?
        AND typeof(value)='text' AND length(CAST(value AS BLOB))=? AND CAST(value AS BLOB)=? LIMIT 2
    """, ("environment", len(GAME), GAME.encode("utf-8"))).fetchall()
    if bound != [(1,)]:
        raise ValueError("Offline learning profile does not match fixed game")
    items = db.execute("""
        SELECT CASE WHEN typeof(session)='text' AND length(CAST(session AS BLOB))=32
                    AND instr(CAST(session AS BLOB), X'00')=0 THEN session END,
               CASE WHEN typeof(seed)='integer' AND seed BETWEEN 300000000 AND 399999999
                    THEN seed END,
               CASE WHEN typeof(steps)='integer' AND steps BETWEEN 1 AND ? THEN steps END
        FROM live_learning_episodes
        WHERE typeof(scope)='text' AND scope COLLATE BINARY=? LIMIT ?
    """, (MAX_EPISODE_ACTIONS, LEDGER_SCOPE, MAX_ROWS + 1)).fetchall()
    if (not 1 <= len(items) <= MAX_ROWS or any(
            sid is None or not SESSION.fullmatch(sid) or seed is None or steps is None
            for sid, seed, steps in items)):
        raise ValueError("Invalid frozen export episode scope or budget")
    if (len({sid for sid, _, _ in items}) != len(items)
            or len({seed for _, seed, _ in items}) != len(items)
            or sum(steps for _, _, steps in items) > MAX_ROWS):
        raise ValueError("Invalid frozen export row budget")
    rows = []
    used = len(_payload(()))
    for sid, seed, steps in sorted(items, key=lambda row: row[1]):
        records = db.execute("""
            SELECT CASE WHEN typeof(step)='integer' AND step BETWEEN 0 AND ? THEN step END,
                   CASE WHEN typeof(context)='text'
                             AND length(CAST(context AS BLOB)) BETWEEN 1 AND ?
                             AND instr(CAST(context AS BLOB), X'00')=0 THEN context END,
                   CASE WHEN typeof(rule)='text'
                             AND length(CAST(rule AS BLOB)) BETWEEN 1 AND ?
                             AND instr(CAST(rule AS BLOB), X'00')=0 THEN rule END,
                   CASE WHEN typeof(reward) IN ('integer','real')
                             AND reward BETWEEN -1000000 AND 1000000 THEN reward END
            FROM live_learning_trials
            WHERE typeof(session)='text' AND session COLLATE BINARY=? LIMIT ?
        """, (steps - 1, MAX_CONTEXT_BYTES, MAX_RULE_BYTES, sid, steps + 1)).fetchall()
        if len(records) != steps or any(None in record for record in records):
            raise ValueError("Invalid frozen export trial shape or byte budget")
        for i, (step, context, rule, reward) in enumerate(sorted(records, key=lambda row: row[0])):
            if step != i:
                raise ValueError("Incomplete frozen export trial sequence")
            row = (context, rule, reward, seed)
            used += len(canonical(row).encode("utf-8")) + bool(rows)
            if used > MAX_BYTES:
                raise ValueError("Frozen snapshot exceeds byte budget")
            rows.append(row)
    return _validated_rows(rows)


def export_snapshot(root, *, moving_domain=None):
    """Read an existing quiescent ledger without approval or profile initialization."""
    scoped = moving_domain is not None
    if scoped:
        from .moving_appearance_scope import selection
        selection(moving_domain, None, freeze=True)
    root = Path(root)
    path = root / "knowledge.sqlite3"
    if str(path.drive).startswith("\\\\") or root.is_symlink() or path.is_symlink():
        raise ValueError("Expected existing local offline learning database")
    path = root.resolve(strict=True) / path.name
    before = _source_identity(path)
    # This intentionally requires a user-selected file with no concurrent writer.
    # Do not silently ignore committed WAL data or create coordination files.
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True, timeout=10)) as db:
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_SQL_VALUE_BYTES)
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        data = _export_appearance(db) if scoped else _payload(_export_rows(db))
    if _source_identity(path) != before:
        raise ValueError("Offline learning database changed during export")
    return data


def publish_snapshot(path, data):
    """Publish a complete file without replacing an existing name."""
    path = Path(path)
    if str(path.drive).startswith("\\\\") or path.parent.is_symlink():
        raise ValueError("Frozen snapshot output must be a local file")
    path = path.parent.resolve(strict=True) / path.name
    temp = None
    try:
        with NamedTemporaryFile(mode="wb", prefix=".frozen-moving-", dir=path.parent, delete=False) as file:
            temp = Path(file.name)
            if file.write(data) != len(data):
                raise OSError("Incomplete frozen snapshot write")
            file.flush()
            os.fsync(file.fileno())
        # A same-directory hard link is an atomic no-replace publication.
        # Fail on unsupported filesystems rather than expose partial bytes.
        os.link(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _pinned_bytes(path, expected_digest):
    if type(expected_digest) is not str or not DIGEST.fullmatch(expected_digest):
        raise ValueError("Expected independent frozen snapshot SHA-256 pin")
    path = Path(path)
    if str(path.drive).startswith("\\\\") or path.is_symlink() or not path.is_file():
        raise ValueError("Expected local regular frozen snapshot")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as fp:
        if not stat.S_ISREG(os.fstat(fp.fileno()).st_mode):
            raise ValueError("Expected local regular frozen snapshot")
        data = fp.read(MAX_BYTES + 1)
    if not 1 <= len(data) <= MAX_BYTES or sha256(data).hexdigest() != expected_digest:
        raise ValueError("Frozen snapshot size or SHA-256 mismatch")
    return data


def _read_pinned(path, expected_digest):
    data = _pinned_bytes(path, expected_digest)
    try:
        raw = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_pairs)
        if (type(raw) is not dict or set(raw) != {"schema_version", "scope", "rows"}
                or type(raw["schema_version"]) is not int or raw["schema_version"] != 1
                or canonical(raw["scope"]) != SCOPE or canonical(raw).encode("utf-8") != data):
            raise ValueError("Frozen snapshot schema or scope mismatch")
        return _validated_rows(raw["rows"])
    except (RecursionError, OverflowError) as exc:
        raise ValueError("Invalid bounded frozen snapshot") from exc


def _read_appearance(path, digest):
    from .moving_appearance_scope import validate
    data = _pinned_bytes(path, digest)
    try:
        raw = json.loads(data.decode("utf-8", errors="strict"), object_pairs_hook=_unique_pairs)
        if (type(raw) is not dict or set(raw) != {"schema_version", "scope", "rows", "episodes", "coverage"}
                or type(raw["schema_version"]) is not int or raw["schema_version"] != 2):
            raise ValueError("Invalid appearance snapshot shape")
        rows, episodes, coverage = validate(raw["rows"], raw["episodes"], frozen=True)
        if _appearance_payload(rows, episodes, coverage) != data:
            raise ValueError("Invalid appearance snapshot scope or coverage")
    except (ValueError, RecursionError, OverflowError, TypeError):
        raise ValueError("Invalid bounded Moving appearance snapshot, scope, or coverage") from None
    return rows, tuple(coverage)


class IncompleteFrozenTrajectory(ValueError):
    """The simulator ran, but its recorded trajectory could not be verified."""


def _no_reasoning(_obs):
    raise AssertionError("Offline frozen playback forbids reasoning")


def play(path, expected_digest, *, authorize=False, seed=720000000, moving_domain=None, moving_appearance=None,
         _measure_latency=False):
    if authorize is not True:
        raise ValueError("Explicit offline frozen Play authorization required")
    if type(seed) is not int or not 0 <= seed < 1000000000:
        raise ValueError("Invalid owned simulator reset seed")
    scoped = moving_domain is not None or moving_appearance is not None
    if scoped:
        from .moving_appearance_scope import END_SEED, LOW_SEED, selection
        selection(moving_domain, moving_appearance)
        if LOW_SEED <= seed < END_SEED:
            raise ValueError("Moving appearance Play requires a reset seed outside the reserved training band")
        rows, coverage = _read_appearance(path, expected_digest)
        if moving_appearance not in coverage:
            raise ValueError("Selected Moving appearance is not qualified in this pinned snapshot")
    else:
        rows = _read_pinned(path, expected_digest)
    return _play_validated_rows(rows, expected_digest, seed, moving_appearance=moving_appearance,
                                _measure_latency=_measure_latency)


def _play_validated_rows(rows, expected_digest, seed, *, moving_appearance=None, _measure_latency=False):
    """Shared owned-simulator loop, after the caller validates pins and scope."""
    scoped = moving_appearance is not None
    domain_report = dict(moving_domain=APPEARANCE_DOMAIN, moving_appearance=moving_appearance) if scoped else {}
    policy = RegionLearner(CAPS, rows, frozen=True, variant=VARIANT)
    with TemporaryDirectory(prefix="cv-play-frozen-") as root:
        tape = Recording(Path(root), max_bytes=1_048_576, terminal_reserve=8192)
        env = MovingPuzzle(appearance=moving_appearance) if scoped else MovingPuzzle()
        try:
            if type(env) is not MovingPuzzle or env.action_capabilities != CAPS:
                raise ValueError("Frozen Play simulator scope changed")
            env.reset(seed)
        except BaseException:
            env.close()
            raise
        report = run_hybrid(env, (), _no_reasoning, max_requests=0, seconds=PLAY_SECONDS,
                            max_actions=PLAY_MAX_ACTIONS, max_age_ms=PLAY_MAX_AGE_MS,
                            recording=tape, expected_capabilities=CAPS,
                            reward_policy=policy, session_mode="play",
                            _measure_frozen_moving_latency=_measure_latency)
        latency = report.pop("latency_samples_ms", None)
        tape.event("session_end", steps=report["actions"], **report)
        if latency is not None:
            report["latency_samples_ms"] = latency
        try:
            trajectory = _trace(tape, report, CAPS)
        except ValueError as exc:
            raise IncompleteFrozenTrajectory(str(exc)) from None
        return dict(report, game=GAME, seed=seed, snapshot_sha256=expected_digest, network_authorized=False,
                    initial_frame=trajectory["initial_frame"], trace=trajectory["trace"],
                    http_requests=0, native_desktop=False, reward_authority="trusted_offline_simulator",
                    recording_retained=False, **domain_report)
