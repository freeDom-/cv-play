"""Descriptive two-frame historical candidate matching, never action alignment."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from .discovery_candidate_raw import _Budget, pinned_recordings_root, read_pinned_recording
from .discovery_evidence import ID, MAX_IMPORT_BYTES
from .discovery_state_audit import _expected_body
from .discovery_states import DIGEST, _comparable_png, _contexts, _has_current_receipt, _opaque_png
from .storage import canonical
from .temporal import _time

MAX_REFERENCES = 4
MAX_MATCHES = 64


@dataclass(frozen=True)
class ClipHistory:
    """Explicit selection supplied by the caller, not obtained from a clip."""

    raw_recordings_root: Path
    references: tuple[str, ...]

    def __post_init__(self):
        if not isinstance(self.raw_recordings_root, Path) or type(self.references) is not tuple or not (
                1 <= len(self.references) <= MAX_REFERENCES):
            raise ValueError("Select a trusted raw sessions tree and 1–4 indexed history references")
        seen = set()
        for ref in self.references:
            if type(ref) is not str or len(ref) != 97 or ref[32] != ":" or (
                    not ID.fullmatch(ref[:32]) or not DIGEST.fullmatch(ref[33:])):
                raise ValueError("Expected SESSION:EVIDENCE_SHA256 history reference")
            if ref[:32] in seen:
                raise ValueError("Select distinct indexed history references")
            seen.add(ref[:32])


def _parse_history_evidence(encoded):
    """Validate the bounded canonical import before any reference file opens."""
    try:
        raw = encoded.decode("utf-8", errors="strict")
        body = json.loads(raw)
        if (type(body) is not dict or set(body) != {"schema_version", "scope", "mode", "source", "clock",
                "initial", "actions"} or type(body["schema_version"]) is not int or body["schema_version"] != 1
                or body["mode"] not in ("explore", "learn") or body["source"] != "native_recording"
                or body["clock"] != "recording_elapsed_seconds" or canonical(body) != raw):
            raise ValueError
        scope, _ = _expected_body(body)

        def frame_check(frame, role, previous):
            if set(frame) != {"sha256", "elapsed", "role"} or frame["role"] != role:
                raise ValueError
            elapsed = _time(frame["elapsed"])
            if elapsed < previous:
                raise ValueError
            return elapsed

        previous = frame_check(body["initial"], "initial", 0)
        terminal = False
        for step, action in enumerate(body["actions"]):
            frames, reward, source = action["frames"], action["reward"], action["reward_source"]
            if (set(action) != {"step", "action", "frames", "reward", "reward_source", "terminal"} or
                    type(action["step"]) is not int or action["step"] != step or terminal or
                    type(action["terminal"]) is not bool or
                    (reward is None and source != "unknown") or (reward is not None and
                     (source not in ("native", "visual_proxy") or type(reward) not in (int, float)
                      or not -1e100 <= reward <= 1e100))):
                raise ValueError
            terminal = action["terminal"]
            if terminal and len(frames) != 2:
                raise ValueError
            for i, frame in enumerate(frames):
                previous = frame_check(frame, ("before", "result")[i] if i < 2 else "passive", previous)
        return raw, body["scope"], scope
    except (ValueError, KeyError, TypeError, RecursionError, OverflowError) as exc:
        raise ValueError("Invalid pinned history evidence") from exc


def _pinned_history_evidence(db, session, expected=None):
    if type(session) is not str or not ID.fullmatch(session):
        raise ValueError("Invalid history session identifier")
    # Never project a malformed SQLite value or let the driver decode it.
    row = db.execute("""SELECT CASE WHEN typeof(evidence)='text'
            AND length(CAST(evidence AS BLOB)) BETWEEN 1 AND ? THEN CAST(evidence AS BLOB) END
        FROM discovery_recordings_v1 WHERE session COLLATE BINARY=? LIMIT 1
    """, (MAX_IMPORT_BYTES, session)).fetchone()
    if row is None or type(row[0]) is not bytes:
        raise ValueError("Missing or oversized pinned history evidence")
    digest = sha256(row[0]).hexdigest()
    if (expected is not None and digest != expected) or not _has_current_receipt(db, session, digest):
        raise ValueError("Pinned history reference is not indexed on its expected evidence")
    result = _parse_history_evidence(row[0])
    environment = result[1]["environment"]  # validated native scope token
    if not db.execute("""SELECT 1 FROM metadata WHERE key COLLATE BINARY='environment'
        AND typeof(value)='text' AND length(CAST(value AS BLOB))=? AND value COLLATE BINARY=? LIMIT 1
    """, (len(environment), environment)).fetchone():
        raise ValueError("Pinned history reference has a different profile binding")
    return result


def history_scope(db, session):
    """Use the same bounded selector only when historical comparison is requested."""
    _, bound, scope = _pinned_history_evidence(db, session)
    return scope, bound["image_size"]


def compare_history(db, scope, history, frames):
    """Return all matching indexed identities in the explicitly selected occurrences."""
    if len(frames) != 2 or any(frame is None for frame in frames) or frames[0] == frames[1]:
        raise ValueError("Historical clip comparison requires two different opaque RGB observations")
    selected = []
    for ref in history.references:
        session, expected = ref.split(":")
        raw, bound, reference_scope = _pinned_history_evidence(db, session, expected)
        if reference_scope != scope:
            raise ValueError("Pinned history reference has a different discovery scope")
        selected.append((session, raw, bound["game"]))

    found = set()
    budget = _Budget()
    with pinned_recordings_root(history.raw_recordings_root) as fd:
        for session, raw, game in selected:
            roles = {}

            def compare_frame(digest, png, image):
                # If any reference PNG cannot be compared, missing matches could
                # otherwise make a competing context falsely look unique.
                if not _comparable_png(png) or not _opaque_png(image):
                    raise ValueError("Pinned history observation cannot be compared as opaque RGB")
                with image.convert("RGB") as color:
                    rgb = color.tobytes()
                if rgb == frames[0]:
                    roles[digest] = 1
                elif rgb == frames[1]:
                    roles[digest] = 2

            try:
                observed = read_pinned_recording(fd, session, game, budget, on_frame_png=compare_frame)
            except (RecursionError, KeyError, TypeError, OverflowError) as exc:
                raise ValueError("Invalid pinned raw history recording") from exc
            if canonical(observed) != raw:
                raise ValueError("Raw history recording differs from pinned discovery evidence")
            previous = 0
            for exact, context in _contexts(observed):
                current = roles.get(exact, 0)
                if previous == 1 and current == 2 and (exact, context) not in found:
                    if not db.execute("""SELECT 1 FROM discovery_state_v1
                        WHERE scope=? AND exact=? AND context=?""", (scope, exact, context)).fetchone():
                        raise ValueError("Pinned historical identity is missing from the index")
                    found.add((exact, context))
                    if len(found) > MAX_MATCHES:
                        raise ValueError("Historical clip candidate budget exceeded")
                previous = current
    return dict(
        status="unique_in_selected_references" if len(found) == 1 else "ambiguous_in_selected_references" if found
               else "no_match_in_selected_references",
        candidates=[dict(sha256=exact, context=context) for exact, context in sorted(found)],
        reference_count=len(selected), raw_references_checked=True, match="adjacent_exact_decoded_rgb",
        authority="descriptive_only", globally_exhaustive=False, capture_verified=False,
        freshness_verified=False, action_alignment=False,
    )
