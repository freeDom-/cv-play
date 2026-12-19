"""Audit discovery-index structure against pinned imports, without reading recordings."""
from collections import deque
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from .actions import ExtendedAction
from .capture_region import validate_region
from .discovery_evidence import (GAME, ID, MAX_IMPORT_BYTES, MAX_IMPORTS, MAX_INDEX_BYTES,
                                 MAX_STEPS, _action, _capabilities)
from .discovery_states import DIGEST, MAX_STATES, VERSION, _bands, _connect, _contexts, _hash
from .native_backend import NATIVE_ENVIRONMENTS
from .storage import canonical

RECEIPTS = "discovery_state_session_v1"
STATES = "discovery_state_v1"
IMPORTS = "discovery_recordings_v1"
SIGNATURE = re.compile(r"[0-9a-f]{16}")
# One initial position and up to six frame references per action.
MAX_REFERENCES = MAX_IMPORTS * (1 + MAX_STEPS * 6)


def _token(pattern, value):
    return type(value) is str and pattern.fullmatch(value) is not None


def _dimensions(value, maximum):
    return (type(value) is list and len(value) == 2 and
            all(type(n) is int and 1 <= n <= edge for n, edge in zip(value, maximum)))


def _frame_digest(frame):
    if type(frame) is not dict or not _token(DIGEST, frame.get("sha256")):
        raise ValueError("Invalid discovery frame identity")


def _expected(raw):
    """Check fields used for state identity; not a replay of the importer."""
    body = json.loads(raw)
    if (type(body) is not dict or type(body.get("schema_version")) is not int or
            body["schema_version"] != 1 or canonical(body) != raw):
        raise ValueError("Invalid discovery evidence format")
    return _expected_body(body)


def _expected_body(body):
    """Validate the discovery identity fields of parsed evidence."""
    scope = body["scope"]
    if (type(scope) is not dict or set(scope) != {"game", "environment", "capture_region",
            "image_size", "capture_size", "action_capabilities"} or
            not _token(GAME, scope["game"]) or scope["environment"] not in NATIVE_ENVIRONMENTS or
            not _dimensions(scope["image_size"], (1280, 960)) or
            (scope["capture_size"] is not None and
             not _dimensions(scope["capture_size"], (2_000_000, 2_000_000)))):
        raise ValueError("Invalid discovery scope")
    region = validate_region(scope["capture_region"])
    if canonical(region) != canonical(scope["capture_region"]):
        raise ValueError("Noncanonical capture region")
    caps = _capabilities(scope["action_capabilities"])
    _frame_digest(body["initial"])
    actions = body["actions"]
    if type(actions) is not list or len(actions) > MAX_STEPS:
        raise ValueError("Invalid discovery action sequence")
    for action in actions:
        frames = action["frames"]
        if type(frames) is not list or not 2 <= len(frames) <= 6:
            raise ValueError("Invalid discovery frame sequence")
        for frame in frames:
            _frame_digest(frame)
        proposal = action["action"]
        if type(proposal) is not dict:
            raise ValueError("Invalid discovery action")
        key = proposal.get("key") if proposal.get("kind") == "tap" else ExtendedAction.parse(proposal).key
        if canonical(_action(proposal, key, caps)) != canonical(proposal):
            raise ValueError("Noncanonical discovery action")
    return _hash([VERSION, scope]), _contexts(body)


def _bounded_text(column, length):
    # Fixed SQL identifiers only. Malformed large SQLite values never reach Python.
    return f"CASE WHEN typeof({column})='text' AND length(CAST({column} AS BLOB))={length} THEN {column} END"


def _band_index_issues(db):
    names = tuple(f"discovery_state_band{band}_v1" for band in range(4))
    indexes = {name: (unique, origin, partial) for name, unique, origin, partial in db.execute(
        'SELECT name, "unique", origin, partial FROM pragma_index_list(?) WHERE name IN (?,?,?,?)',
        (STATES, *names))}
    missing = malformed = 0
    for band, name in enumerate(names):
        if name not in indexes:
            missing += 1
            continue
        # Auxiliary table columns in a WITHOUT ROWID index aren't lookup keys.
        # index_info hides ordering and collation; a NOCASE scope can force a
        # full scan even with the canonical key names and explicit INDEXED BY.
        keys = [(column, descending, collation) for _, _, column, descending, collation, key in
                db.execute(f"PRAGMA index_xinfo({name})") if key]
        expected = [(column, 0, "BINARY") for column in ("scope", f"b{band}", "context")]
        if indexes[name] != (0, "c", 0) or keys != expected:
            malformed += 1
    return missing, malformed


def _first_writer_feasibility(precedes, status, pinned):
    """Check existence of a first-writer order over the audited contexts only."""
    feasible = None
    count = None
    reason = "structural_issues" if status == "inconsistent" else "no_indexed_receipts"
    if status == "structurally_consistent":
        # At most MAX_IMPORTS sessions and MAX_IMPORTS*(MAX_IMPORTS-1) unique
        # edges. Only sessions incident on a constraint enter this graph; isolated
        # indexed receipts can occur anywhere without affecting feasibility.
        indegree = {}
        count = 0
        for first, later in precedes.items():
            indegree.setdefault(first, 0)
            count += len(later)
            for session in later:
                indegree[session] = indegree.get(session, 0) + 1
        pending = deque(session for session, degree in indegree.items() if not degree)
        visited = 0
        while pending:
            first = pending.popleft()
            visited += 1
            for session in precedes.get(first, ()):
                indegree[session] -= 1
                if indegree[session] == 0:
                    pending.append(session)
        feasible = visited == len(indegree)
        reason = "no_precedence_cycle" if feasible else "precedence_cycle"
    return dict(feasible=feasible, reason=reason, indexed_receipts=pinned,
                distinct_precedence_constraints=count, scope="current_indexed_receipt_contexts_only",
                original_order_verified=False, record_origin_verified=False, raw_recordings_checked=False)


def _audit(db, *, check_rebuild_order=False):
    known = {row[0] for row in db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name IN (?,?,?)",
        (IMPORTS, RECEIPTS, STATES))}
    report = dict(schema_version=1, state_encoder=VERSION, authority="descriptive_only",
                  pixels_verified=False, repaired=False, imported_sessions=0,
                  unindexed_imports=0, pinned_sessions=0, examined_state_rows=0,
                  expected_keys=0, keys_with_multiple_sources=0)
    issues = dict(partial_index_schema=int((RECEIPTS in known) != (STATES in known)),
                  invalid_import_rows=0, invalid_receipts=0, orphan_receipts=0,
                  stale_receipts=0, malformed_pinned_sources=0, missing_keys=0,
                  unexpected_rows=0, invalid_representatives=0, malformed_features=0,
                  missing_band_indexes=0, malformed_band_indexes=0)
    markers = {}
    if RECEIPTS in known:
        for i, (session, evidence) in enumerate(db.execute(
                f"SELECT {_bounded_text('session', 32)},{_bounded_text('evidence', 64)} "
                f"FROM {RECEIPTS} LIMIT ?", (MAX_IMPORTS + 1,))):
            if i == MAX_IMPORTS:
                raise ValueError("Discovery audit receipt budget exceeded")
            if not _token(ID, session) or not _token(DIGEST, evidence):
                issues["invalid_receipts"] += 1
            if _token(ID, session):
                markers[session] = evidence if _token(DIGEST, evidence) else None

    expected = {}
    evidence_bytes = references = 0
    absent = object()
    if IMPORTS in known:
        for session, size, encoded in db.execute(
                f"SELECT {_bounded_text('session', 32)}, length(CAST(evidence AS BLOB)), "
                "CASE WHEN typeof(evidence)='text' AND length(CAST(evidence AS BLOB))<=? "
                f"THEN CAST(evidence AS BLOB) END FROM {IMPORTS} LIMIT ?", (MAX_IMPORT_BYTES, MAX_IMPORTS + 1)):
            report["imported_sessions"] += 1
            evidence_bytes += size or 0
            if report["imported_sessions"] > MAX_IMPORTS or evidence_bytes > MAX_INDEX_BYTES:
                raise ValueError("Discovery audit import budget exceeded")
            if not _token(ID, session):
                issues["invalid_import_rows"] += 1
                continue
            pin = markers.pop(session, absent)
            if type(encoded) is not bytes:
                issues["invalid_import_rows"] += 1
                continue
            try:
                raw = encoded.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                issues["invalid_import_rows"] += 1
                continue
            if pin is absent:
                report["unindexed_imports"] += 1
                continue
            if pin is None:
                continue
            if sha256(encoded).hexdigest() != pin:
                issues["stale_receipts"] += 1
                continue
            try:
                scope, contexts = _expected(raw)
            except (ValueError, KeyError, TypeError, RecursionError, OverflowError):
                issues["malformed_pinned_sources"] += 1
                continue
            report["pinned_sessions"] += 1
            for ordinal, (exact, context) in enumerate(contexts):
                references += 1
                if references > MAX_REFERENCES:
                    raise ValueError("Discovery audit reference budget exceeded")
                owners = expected.setdefault((scope, exact, context), {})
                # Duplicate observations within a session have the first ordinal.
                owners.setdefault(session, ordinal)
                if len(expected) > MAX_STATES:
                    raise ValueError("Discovery audit expected-state budget exceeded")
    issues["orphan_receipts"] = len(markers)
    report["expected_keys"] = len(expected)
    report["keys_with_multiple_sources"] = sum(len(owners) > 1 for owners in expected.values())

    seen = set()
    precedes = {} if check_rebuild_order else None
    if STATES in known:
        issues["missing_band_indexes"], issues["malformed_band_indexes"] = _band_index_issues(db)
        identity = ",".join(_bounded_text(column, 64) for column in ("scope", "exact", "context"))
        for scope, exact, context, session, ordinal, sig, rgb_valid, *bands in db.execute(
                f"SELECT {identity},{_bounded_text('session', 32)},"
                "CASE WHEN typeof(ordinal)='integer' THEN ordinal END,"
                f"{_bounded_text('signature', 16)},typeof(rgb)='blob' AND length(rgb)=192,"
                "CASE WHEN typeof(b0)='integer' THEN b0 END,CASE WHEN typeof(b1)='integer' THEN b1 END,"
                "CASE WHEN typeof(b2)='integer' THEN b2 END,CASE WHEN typeof(b3)='integer' THEN b3 END "
                f"FROM {STATES} LIMIT ?", (MAX_STATES + 1,)):
            report["examined_state_rows"] += 1
            if report["examined_state_rows"] > MAX_STATES:
                raise ValueError("Discovery audit stored-state budget exceeded")
            key = (scope, exact, context)
            owners = expected.get(key)
            if owners is None or key in seen:
                issues["unexpected_rows"] += 1
            else:
                seen.add(key)
                if session not in owners or ordinal != owners[session]:
                    issues["invalid_representatives"] += 1
                elif precedes is not None and len(owners) > 1:
                    # Each key is visited once, and owners already folds repeats
                    # within a session to its checked first ordinal. A persisted
                    # owner must have written the key before every other owner.
                    # Total membership visits are bounded by MAX_REFERENCES.
                    precedes.setdefault(session, set()).update(other for other in owners if other != session)
            if rgb_valid != 1 or not _token(SIGNATURE, sig) or bands != _bands(int(sig, 16)):
                issues["malformed_features"] += 1
    issues["missing_keys"] = len(expected) - len(seen)
    status = ("inconsistent" if any(issues.values()) else
              "structurally_consistent" if report["pinned_sessions"] else "not_indexed")
    if precedes is not None:
        report["first_writer_order"] = _first_writer_feasibility(precedes, status, report["pinned_sessions"])
    return dict(report, status=status, issues=issues)


def audit_state_index(root, *, check_rebuild_order=False):
    """Read one bounded snapshot. Never repairs data or reassigns provenance."""
    with closing(_connect(Path(root).resolve())) as db:
        # Remaining textual fields are constrained identifiers or schema tokens.
        # A non-UTF-8 token is replaced, then rejected by its allowlist check.
        # Evidence itself is fetched as bounded bytes and decoded strictly.
        db.text_factory = lambda value: value.decode("utf-8", errors="replace")
        # Bound SQLite value/row materialization as well as Python row intake.
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH,
                    min(db.getlimit(sqlite3.SQLITE_LIMIT_LENGTH), MAX_IMPORT_BYTES + 64 * 1024))
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        return _audit(db, check_rebuild_order=check_rebuild_order)
