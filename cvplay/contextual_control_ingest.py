"""Read-only admission diagnostics for native mixed-control recordings."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from .discovery_evidence import GAME, MAX_IMPORT_BYTES, _member, _read_recording
from .storage import canonical
from .temporal import ID


def _receipt(db, session):
    exists = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='discovery_recordings_v1'"
    ).fetchone()
    if not exists:
        raise ValueError("Import the native discovery recording first")
    row = db.execute(
        """SELECT CASE WHEN length(CAST(evidence AS BLOB)) <= ? THEN evidence END
           FROM discovery_recordings_v1 WHERE session=?""",
        (MAX_IMPORT_BYTES, session),
    ).fetchone()
    if row is None:
        raise ValueError("No import receipt for this session; use the original source session")
    raw, = row
    if type(raw) is not str:
        raise ValueError("Invalid or oversized native discovery import receipt")
    body = json.loads(raw)
    scope = body.get("scope") if type(body) is dict else None
    game = scope.get("game") if type(scope) is dict else None
    if type(game) is not str or not GAME.fullmatch(game):
        raise ValueError("Invalid game in native discovery import receipt")
    return raw, game


def _eligibility(session, body):
    """Describe v1 evidence gaps without interpreting post-action frames as baselines."""
    actions = body["actions"]
    scope = body["scope"]
    post_action_counts = [
        sum(frame["role"] in ("result", "passive") for frame in entry["frames"])
        for entry in actions
    ]
    reasons = ["no_matched_no_action_window", "no_verified_encoder"]
    if scope["capture_size"] is None:
        reasons.append("no_verified_capture_size")
    if not actions:
        reasons.append("no_recorded_action")
    elif not any(count >= 2 for count in post_action_counts):
        reasons.append("no_multi_frame_post_action_window")
    # Event elapsed values in v1 are recorder timestamps. Even a result and
    # several temporal_sample frames cannot establish settled sample offsets
    # relative to the input release, or to a separate no-action control.
    reasons.append("no_verified_settled_sampling_schedule")
    return {
        "schema_version": 1,
        "source_session": session,
        "game": scope["game"],
        "environment": scope["environment"],
        "capture_size": scope["capture_size"],
        "status": "ineligible",
        "reasons": reasons,
        "action_kinds": dict(sorted(Counter(entry["action"]["kind"] for entry in actions).items())),
        "actions_with_multiple_post_action_frames": sum(count >= 2 for count in post_action_counts),
        "eligible_trials": 0,
        "matched_no_action_windows": 0,
        "control_ledger_written": False,
        "dispatch_authority": False,
        "reward_inferred": False,
        "causal": False,
    }


def inspect_recording(root, session):
    """Revalidate the imported v1 source before reporting #224 admission gaps."""
    if type(session) is not str or not ID.fullmatch(session):
        raise ValueError("Invalid native discovery session identifier")
    root = Path(root).resolve()
    database = _member(root, "knowledge.sqlite3")
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=10)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        raw, game = _receipt(db, session)
        body, _ = _read_recording(root, session, game)
        if canonical(body) != raw:
            raise ValueError("Source recording differs from its stored native discovery import")
        binding = db.execute("SELECT value FROM metadata WHERE key='environment'").fetchone()
        if binding != (body["scope"]["environment"],):
            raise ValueError("Recording does not match the bound native profile")
        return _eligibility(session, body)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--session", required=True)
    args = parser.parse_args(argv)
    try:
        report = inspect_recording(args.profile, args.session)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
