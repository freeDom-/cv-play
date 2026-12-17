"""Check a pinned discovery route against distinct indexed evidence offline."""
from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import stat

from .discovery_graph import _route_evidence_in_snapshot
from .discovery_planner import _replay_candidate
from .discovery_route_receipts import _receipt_from_route
from .discovery_states import DIGEST, _connect, _evidence
from .storage import canonical

MAX_RECEIPT_BYTES = 128 * 1024


def _transition_content(action):
    """Ignore timestamps and duplicate frame padding."""
    hashes = []
    for frame in action["frames"]:
        digest = frame["sha256"]
        if not hashes or hashes[-1] != digest:
            hashes.append(digest)
    return canonical([action["action"], hashes])


def check_held_out_route(root, data, expected_digest, trial):
    """Replay exact states offline; distinguish input content, not capture lineage."""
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

    with closing(_connect(Path(root).resolve())) as db:
        db.execute("BEGIN")
        candidate, sources, traces = _route_evidence_in_snapshot(db, sessions, start, goal, limit)
        if _receipt_from_route(candidate, sources, start, goal, limit).data != data:
            raise ValueError("Route receipt no longer matches the indexed evidence")
        raw = _evidence(db, trial)
        digest = sha256(raw.encode()).hexdigest()
        if db.execute("SELECT evidence FROM discovery_state_session_v1 WHERE session=?", (trial,)).fetchone() != (digest,):
            raise ValueError("Held-out recording is not indexed on its current evidence")
        if digest in {source["evidence_sha256"] for source in sources}:
            raise ValueError("Held-out recording duplicates pinned route evidence")
        body = json.loads(raw)
        report = _replay_candidate(candidate, body, trial, start)
        if report["status"] != "complete":
            raise ValueError(f"Held-out offline replay did not complete: {report['reason'] or report['status']}")
        observed_training = {
            _transition_content(action) for _, pinned in traces for action in pinned["actions"]
        }
        replayed = body["actions"][:report["verified"]]
        if all(_transition_content(action) in observed_training for action in replayed):
            raise ValueError("Held-out replay has no distinct observed transition content")
    return dict(schema_version=1, format="discovery-route-offline-replay-v1",
                route_receipt_sha256=expected_digest, trial=trial,
                trial_evidence_sha256=digest, replayed_transitions=report["verified"],
                source_check="distinct_indexed_evidence_and_transition_content",
                authority="descriptive_only", capture_independence_verified=False,
                verified_delivery=False, approved_for_play=False)


def _read_receipt(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected regular route receipt file")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError("Expected regular route receipt file")
        return handle.read(MAX_RECEIPT_BYTES + 1)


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
