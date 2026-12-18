"""Check a pinned discovery route against distinct indexed evidence offline."""
from argparse import ArgumentParser
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import stat

from .discovery_graph import _route_evidence_in_snapshot
from .discovery_planner import _replay_candidate
from .discovery_route_receipts import _receipt_from_route
from .discovery_states import DIGEST, _connect, _evidence, _has_current_receipt
from .storage import canonical

MAX_RECEIPT_BYTES = 128 * 1024


def _transition_key(action):
    """Bind the exact action and both endpoint images, not frame ordering."""
    frames = action["frames"]
    return canonical(action["action"]), frames[0]["sha256"], frames[-1]["sha256"]


def _check_distinct_replay(replayed, traces):
    source_keys = set()
    known_frames = set()
    for _, pinned in traces:
        known_frames.add(pinned["initial"]["sha256"])
        for action in pinned["actions"]:
            source_keys.add(_transition_key(action))
            known_frames.update(frame["sha256"] for frame in action["frames"])
    if not replayed or any(_transition_key(action) not in source_keys for action in replayed):
        raise ValueError("Held-out replay lacks exact action and endpoint lineage")
    # Moving, repeating, or omitting already observed frames is not new
    # evidence, even if the same image was seen on another transition.
    if not any(frame["sha256"] not in known_frames
               for action in replayed for frame in action["frames"][1:-1]):
        raise ValueError("Held-out replay has no distinct observed transition content")


@dataclass(frozen=True)
class _CheckedRoute:
    receipt: dict
    scope: dict
    replay: dict
    route: dict
    sources: list
    original_trial: dict


@contextmanager
def _snapshot(root):
    with closing(_connect(Path(root).resolve())) as db:
        db.execute("BEGIN")
        yield db


def check_held_out_route(root, data, expected_digest, trial):
    """Replay exact states offline; distinguish input content, not capture lineage."""
    bound = _pinned_receipt(data, expected_digest, trial)
    with _snapshot(root) as db:
        return _checked_route_in_snapshot(db, bound, trial).replay


def _pinned_receipt(data, expected_digest, trial):
    if (type(data) is not bytes or not 1 <= len(data) <= MAX_RECEIPT_BYTES or
            type(expected_digest) is not str or not DIGEST.fullmatch(expected_digest)):
        raise ValueError("Expected bounded route receipt and its pinned SHA-256")
    if sha256(data).hexdigest() != expected_digest:
        raise ValueError("Route receipt digest mismatch")
    try:
        payload = json.loads(data.decode("utf-8"))
        sessions = [source["session"] for source in payload["sources"]]
        start, goal, limit = (payload[field] for field in ("start", "goal", "max_hops"))
    except (TypeError, KeyError, RecursionError) as exc:
        raise ValueError("Invalid route receipt") from exc
    if trial in sessions:
        raise ValueError("Held-out session is a pinned route source")
    return data, expected_digest, payload, sessions, start, goal, limit


def _has_profile_binding(db, environment):
    """Match the exact bound scope without returning stored metadata."""
    if type(environment) is not str:
        return False
    return db.execute("""
        SELECT 1 FROM metadata WHERE key='environment' AND typeof(value)='text'
        AND length(value)=? AND value COLLATE BINARY=?
    """, (len(environment), environment)).fetchone() is not None


def _checked_route_in_snapshot(db, bound, trial, *, require_bound_profile=False):
    """Check receipt, source evidence and the original replay in the caller's snapshot."""
    data, expected_digest, payload, sessions, start, goal, limit = bound
    candidate, sources, traces = _route_evidence_in_snapshot(db, sessions, start, goal, limit)
    if _receipt_from_route(candidate, sources, start, goal, limit).data != data:
        raise ValueError("Route receipt no longer matches the indexed evidence")
    raw = _evidence(db, trial)
    digest = sha256(raw.encode()).hexdigest()
    if not _has_current_receipt(db, trial, digest):
        raise ValueError("Held-out recording is not indexed on its current evidence")
    if digest in {source["evidence_sha256"] for source in sources}:
        raise ValueError("Held-out recording duplicates pinned route evidence")
    body = json.loads(raw)
    if require_bound_profile and not _has_profile_binding(db, body["scope"]["environment"]):
        raise ValueError("Profile binding does not match the candidate route scope")
    report = _replay_candidate(candidate, body, trial, start)
    if report["status"] != "complete":
        raise ValueError(f"Held-out offline replay did not complete: {report['reason'] or report['status']}")
    _check_distinct_replay(body["actions"][:report["verified"]], traces)
    replay = dict(schema_version=1, format="discovery-route-offline-replay-v1",
                  route_receipt_sha256=expected_digest, trial=trial,
                  trial_evidence_sha256=digest, replayed_transitions=report["verified"],
                  source_check="distinct_indexed_evidence_and_unseen_frame_digest",
                  authority="descriptive_only", capture_independence_verified=False,
                  verified_delivery=False, approved_for_play=False)
    return _CheckedRoute(payload, body["scope"], replay, candidate, traces, body)


def _read_local_artifact(path, max_bytes):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected regular local route artifact file")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError("Expected regular local route artifact file")
        return handle.read(max_bytes + 1)


def _read_receipt(path):
    return _read_local_artifact(path, MAX_RECEIPT_BYTES)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--trial", required=True)
    args = parser.parse_args(argv)
    try:
        report = check_held_out_route(args.profile, _read_receipt(args.receipt),
                                      args.receipt_sha256, args.trial)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(canonical(report))


if __name__ == "__main__":
    main()
