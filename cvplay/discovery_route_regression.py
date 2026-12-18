"""Descriptive regression of a frozen route against an explicit indexed cohort."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from .discovery_candidate_route import (MAX_BYTES, _candidate_inputs,
                                         _verify_candidate_in_snapshot)
from .discovery_evidence import ID
from .discovery_planner import _replay_candidate
from .discovery_route_holdout import _read_local_artifact, _snapshot
from .discovery_state_audit import _expected
from .discovery_states import DIGEST, ORIGIN, _evidence
from .storage import canonical

MAX_COHORT_BYTES = 4096
MAX_TRIALS = 8
STATUSES = ("matched", "recorded_mismatch", "unknown", "unavailable")


def _object(pairs):
    value = {}
    for key, entry in pairs:
        if key in value:
            raise ValueError("Duplicate cohort field")
        value[key] = entry
    return value


def _cohort(data, expected_digest):
    if (type(data) is not bytes or not 1 <= len(data) <= MAX_COHORT_BYTES or
            type(expected_digest) is not str or not DIGEST.fullmatch(expected_digest) or
            sha256(data).hexdigest() != expected_digest):
        raise ValueError("Expected bounded cohort and its pinned SHA-256")
    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=_object)
        if (type(value) is not dict or set(value) != {"schema_version", "trials"} or
                type(value["schema_version"]) is not int or value["schema_version"] != 1 or
                type(value["trials"]) is not list or not 1 <= len(value["trials"]) <= MAX_TRIALS):
            raise ValueError("Expected a bounded route regression cohort")
        ids, digests = set(), set()
        for row in value["trials"]:
            if (type(row) is not dict or set(row) != {"session", "evidence_sha256"} or
                    type(row["session"]) is not str or not ID.fullmatch(row["session"]) or
                    type(row["evidence_sha256"]) is not str or not DIGEST.fullmatch(row["evidence_sha256"])):
                raise ValueError("Invalid cohort trial pin")
            if row["session"] in ids or row["evidence_sha256"] in digests:
                raise ValueError("Duplicate cohort trial pin")
            ids.add(row["session"])
            digests.add(row["evidence_sha256"])
    except (UnicodeError, RecursionError, json.JSONDecodeError):
        raise ValueError("Invalid route regression cohort") from None
    return value["trials"]


def _frames(body):
    return {body["initial"]["sha256"]} | {frame["sha256"] for action in body["actions"]
                                         for frame in action["frames"]}


def _fingerprint(body, steps):
    """Ignore clocks, rewards, repeated interior images and post-route material."""
    transitions = []
    for action in body["actions"][:steps]:
        frames = action["frames"]
        endpoints = [frames[0]["sha256"], frames[-1]["sha256"]]
        interior = {frame["sha256"] for frame in frames[1:-1]}.difference(endpoints)
        transitions.append([action["action"], endpoints, sorted(interior)])
    return canonical([body["initial"]["sha256"], transitions])


def _trial(db, entry, checked, excluded_ids, excluded_hashes):
    session, digest = entry["session"], entry["evidence_sha256"]
    if session in excluded_ids or digest in excluded_hashes:
        return None, "pinned_source_or_original_trial"
    try:
        raw = _evidence(db, session)
    except ValueError:
        return None, "missing_or_invalid_evidence"
    if sha256(raw.encode()).hexdigest() != digest:
        return None, "evidence_pin_changed"
    if db.execute("SELECT evidence FROM discovery_state_session_v1 WHERE session=?",
                  (session,)).fetchone() != (digest,):
        return None, "not_indexed"
    try:
        scope, _ = _expected(raw)
        body = json.loads(raw)
    except (ValueError, KeyError, TypeError, RecursionError):
        return None, "invalid_evidence"
    if scope != checked.receipt["discovery_scope_sha256"]:
        return None, "scope_mismatch"
    return body, None


def _evaluate(checked, row, body, unique_frames):
    if f'{body["initial"]["sha256"]}:{ORIGIN}' != checked.receipt["start"]:
        return dict(row, status="unknown", reason="unexpected_start")
    result = _replay_candidate(checked.route, body, row["session"], checked.receipt["start"])
    reached = result["verified"]
    if result["status"] == "complete":
        # Like the original offline replay, endpoints alone are insufficient.
        selected = [frame for action in body["actions"][:reached] for frame in action["frames"][1:-1]]
        status, reason = "matched", None
    elif result["reason"] == "unexpected_after":
        # The same recorded action reached different pixels. Its new endpoint
        # can distinguish it without requiring intermediate keyframes.
        selected = body["actions"][reached]["frames"][1:]
        status, reason = "recorded_mismatch", "unexpected_after"
    else:
        # A different recorded action is not evidence that the planned one fails.
        return dict(row, status="unknown", reason=result["reason"])
    if not any(frame["sha256"] in unique_frames for frame in selected):
        return dict(row, status="unavailable", reason="no_distinct_route_frames")
    return dict(row, status=status, reason=reason, verified_transitions=reached)


def check_route_regression(root, candidate, cohort, *, candidate_sha256, scope_sha256, cohort_sha256):
    """Recheck frozen sources/original trial and evaluate cohort on one read-only snapshot."""
    entries = _cohort(cohort, cohort_sha256)
    bound, trial = _candidate_inputs(candidate, candidate_sha256, scope_sha256)
    with _snapshot(root) as db:
        _, checked = _verify_candidate_in_snapshot(db, candidate, bound, trial, scope_sha256)
        pins = checked.receipt["sources"] + [
            dict(session=trial, evidence_sha256=checked.replay["trial_evidence_sha256"])]
        excluded_ids = {pin["session"] for pin in pins}
        excluded_hashes = {pin["evidence_sha256"] for pin in pins}
        known_bodies = [body for _, body in checked.sources] + [checked.original_trial]
        steps = len(checked.route["steps"])
        known_frames = set().union(*map(_frames, known_bodies))
        known_fingerprints = {_fingerprint(body, steps) for body in known_bodies}
        loaded = [_trial(db, entry, checked, excluded_ids, excluded_hashes) for entry in entries]
        frames = [_frames(body) if body is not None else set() for body, _ in loaded]
        fingerprints = [_fingerprint(body, steps) if body is not None else None for body, _ in loaded]
        frequency = Counter(fingerprint for fingerprint in fingerprints if fingerprint is not None)
        occurrences = Counter(frame for seen in frames for frame in seen)
        reports = []
        for entry, (body, reason), seen, fingerprint in zip(entries, loaded, frames, fingerprints):
            if reason:
                row = dict(entry, status="unavailable", reason=reason)
            elif fingerprint in known_fingerprints or frequency[fingerprint] > 1:
                row = dict(entry, status="unavailable", reason="reused_route_trace")
            else:
                unique = {frame for frame in seen - known_frames if occurrences[frame] == 1}
                row = _evaluate(checked, entry, body, unique)
            reports.append(row)
    counts = Counter(row["status"] for row in reports)
    return dict(schema_version=1, format="discovery-route-regression-v1",
                candidate_sha256=candidate_sha256, scope_sha256=scope_sha256,
                cohort_sha256=cohort_sha256, selection="operator_selected",
                candidate_evidence_matches=True, trials=reports,
                counts={status: counts[status] for status in STATUSES},
                capture_independence_verified=False, chronology_verified=False,
                verified_delivery=False, executable=False, approved_for_play=False,
                promotion=False, authority="descriptive_only")


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--candidate-sha256", required=True)
    parser.add_argument("--scope-sha256", required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--cohort-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        report = check_route_regression(
            args.profile, _read_local_artifact(args.candidate, MAX_BYTES),
            _read_local_artifact(args.cohort, MAX_COHORT_BYTES),
            candidate_sha256=args.candidate_sha256, scope_sha256=args.scope_sha256,
            cohort_sha256=args.cohort_sha256)
    except (OSError, sqlite3.Error):
        parser.error("Could not read the pinned route inputs or discovery database")
    except (ValueError, TypeError, KeyError, StopIteration, RecursionError):
        # Even a corrupted database's nested JSON/type errors can contain data.
        parser.error("Pinned route inputs or discovery evidence are invalid")
    print(canonical(report))


if __name__ == "__main__":
    main()
