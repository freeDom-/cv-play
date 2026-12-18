"""Freeze and verify a local, non-executable route candidate from exact evidence."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from .capture_region import validate_region
from .discovery_evidence import GAME, _capabilities
from .discovery_route_holdout import (_checked_route_in_snapshot, _pinned_receipt,
                                       _read_local_artifact, _read_receipt, _snapshot)
from .discovery_states import DIGEST, VERSION, _hash
from .native_backend import NATIVE_ENVIRONMENTS
from .storage import canonical

SCHEMA_VERSION = 1
FORMAT = "discovery-candidate-route-v1"
MAX_BYTES = 128 * 1024
_SCOPE_FIELDS = {"game", "environment", "capture_region", "image_size", "capture_size",
                 "action_capabilities"}


@dataclass(frozen=True)
class CandidateRoute:
    """Immutable candidate bytes; never a source of approval or input authority."""

    data: bytes

    @property
    def digest(self):
        return sha256(self.data).hexdigest()


def _pin(value, label):
    if type(value) is not str or not DIGEST.fullmatch(value):
        raise ValueError(f"Expected pinned {label} SHA-256")


def _dimensions(value, maxima):
    return (type(value) is list and len(value) == 2 and
            all(type(n) is int and 1 <= n <= m for n, m in zip(value, maxima)))


def _check_scope(scope, expected):
    if (type(scope) is not dict or set(scope) != _SCOPE_FIELDS or
            type(scope["game"]) is not str or not GAME.fullmatch(scope["game"]) or
            scope["environment"] not in NATIVE_ENVIRONMENTS or
            not _dimensions(scope["image_size"], (1280, 960)) or
            not _dimensions(scope["capture_size"], (2_000_000, 2_000_000))):
        raise ValueError("Unsupported native candidate route scope")
    _capabilities(scope["action_capabilities"])
    validate_region(scope["capture_region"])
    if _hash([VERSION, scope]) != expected:
        raise ValueError("Candidate route scope mismatch")


def compile_candidate_route(root, receipt, *, receipt_sha256, expected_scope_sha256, trial):
    """Rebuild the pinned route and replay it, then freeze only checked evidence."""
    _pin(expected_scope_sha256, "discovery scope")
    bound = _pinned_receipt(receipt, receipt_sha256, trial)
    with _snapshot(root) as db:
        checked = _checked_route_in_snapshot(db, bound, trial, require_bound_profile=True)
        return _compile_checked(checked, expected_scope_sha256)


def _compile_checked(checked, expected_scope_sha256):
    route, scope, replay = checked.receipt, checked.scope, checked.replay
    _check_scope(scope, expected_scope_sha256)
    # The receipt is re-derived byte-for-byte before replay. RouteGuard has
    # already checked allowed action shapes and exact contextual postconditions.
    if (route["state_encoder"] != VERSION or route["discovery_scope_sha256"] != expected_scope_sha256 or
            replay["replayed_transitions"] != len(route["steps"])):
        raise ValueError("Unsupported candidate route guard")
    payload = dict(
        schema_version=SCHEMA_VERSION, format=FORMAT,
        scope=scope, scope_sha256=expected_scope_sha256, route_receipt=route, offline_replay=replay,
        authority="descriptive_only", executable=False, approved_for_play=False, promotion=False,
    )
    data = canonical(payload).encode("utf-8")
    if len(data) > MAX_BYTES:
        raise ValueError("Candidate route exceeds size limit")
    return CandidateRoute(data)


def verify_candidate_route(root, data, *, expected_digest, expected_scope_sha256):
    """Authenticate candidate bytes and independently rederive current evidence."""
    bound, trial = _candidate_inputs(data, expected_digest, expected_scope_sha256)
    with _snapshot(root) as db:
        expected, _ = _verify_candidate_in_snapshot(db, data, bound, trial, expected_scope_sha256)
        return expected


def verify_candidate_raw_recordings(profile, data, *, raw_recordings_root, expected_digest,
                                    expected_scope_sha256):
    """Match an explicit raw tree to frozen evidence from a trusted profile.

    Indexed verification uses the existing SQLite interface. The independent
    raw root is descriptor-pinned only after that SQLite snapshot is closed.
    Neither physical co-location, a filesystem snapshot, nor original whole-log
    byte identity is verified.
    """
    from .discovery_candidate_raw import check_pinned_recordings, pinned_recordings_root

    bound, trial = _candidate_inputs(data, expected_digest, expected_scope_sha256)
    with _snapshot(profile) as db:
        expected, checked = _verify_candidate_in_snapshot(db, data, bound, trial, expected_scope_sha256)
    with pinned_recordings_root(raw_recordings_root) as sessions_fd:
        count = check_pinned_recordings(sessions_fd, checked, trial)
    return expected, count


def _candidate_inputs(data, expected_digest, expected_scope_sha256):
    _pin(expected_digest, "candidate route")
    if type(data) is not bytes or not 1 <= len(data) <= MAX_BYTES:
        raise ValueError("Invalid candidate route size")
    if sha256(data).hexdigest() != expected_digest:
        raise ValueError("Candidate route digest mismatch")
    try:
        payload = json.loads(data.decode("utf-8"))
        if (type(payload) is not dict or type(payload.get("schema_version")) is not int or
                payload["schema_version"] != SCHEMA_VERSION or payload.get("format") != FORMAT):
            raise ValueError("Unsupported candidate route format")
        receipt = canonical(payload["route_receipt"]).encode("utf-8")
        replay = payload["offline_replay"]
        receipt_sha256, trial = replay["route_receipt_sha256"], replay["trial"]
    except (TypeError, KeyError, RecursionError) as exc:
        raise ValueError("Invalid candidate route") from exc
    _pin(expected_scope_sha256, "discovery scope")
    return _pinned_receipt(receipt, receipt_sha256, trial), trial


def _verify_candidate_in_snapshot(db, data, bound, trial, expected_scope_sha256):
    checked = _checked_route_in_snapshot(db, bound, trial, require_bound_profile=True)
    expected = _compile_checked(checked, expected_scope_sha256)
    if expected.data != data:
        raise ValueError("Candidate route differs from checked evidence")
    return expected, checked


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    compile_cmd = commands.add_parser("compile")
    compile_cmd.add_argument("--receipt", required=True, type=Path)
    compile_cmd.add_argument("--receipt-sha256", required=True)
    compile_cmd.add_argument("--trial", required=True)
    verify_cmd = commands.add_parser("verify")
    verify_cmd.add_argument("--candidate", required=True, type=Path)
    verify_cmd.add_argument("--candidate-sha256", required=True)
    verify_cmd.add_argument("--raw-recordings-root", type=Path,
                            help="explicit local POSIX directory containing raw session subdirectories")
    for command in (compile_cmd, verify_cmd):
        command.add_argument("--profile", required=True, type=Path)
        command.add_argument("--scope-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "compile":
            candidate = compile_candidate_route(
                args.profile, _read_receipt(args.receipt), receipt_sha256=args.receipt_sha256,
                expected_scope_sha256=args.scope_sha256, trial=args.trial)
            print(candidate.data.decode("utf-8"), end="")
        else:
            opts = dict(expected_digest=args.candidate_sha256, expected_scope_sha256=args.scope_sha256)
            raw = {}
            if args.raw_recordings_root is not None:
                from .discovery_clip import _clip_directory, _read_member

                with _clip_directory(args.candidate) as (parent_fd, name):
                    data = _read_member(parent_fd, name, MAX_BYTES)
                candidate, count = verify_candidate_raw_recordings(
                    args.profile, data, raw_recordings_root=args.raw_recordings_root, **opts,
                )
                raw = dict(raw_recording_count=count, referenced_png_bytes_verified=True,
                           canonical_log_evidence_matches=True, original_log_bytes_verified=False,
                           profile_co_location_verified=False, capture_independence_verified=False,
                           visual_outcome_verified=False)
            else:
                candidate = verify_candidate_route(
                    args.profile, _read_local_artifact(args.candidate, MAX_BYTES), **opts)
            print(canonical(dict(candidate_sha256=candidate.digest, offline_evidence_matches=True,
                                 executable=False, approved_for_play=False, **raw)))
    except (OSError, sqlite3.Error):
        if args.command == "verify" and args.raw_recordings_root is not None:
            parser.error("Could not read the pinned raw recordings or route inputs")
        parser.error("Could not read the pinned route inputs or discovery database")
    except (ValueError, TypeError, KeyError, StopIteration, RecursionError, OverflowError):
        if args.command == "verify" and args.raw_recordings_root is not None:
            parser.error("Pinned raw recordings or route inputs are invalid, unsupported or over budget")
        parser.error("Pinned route inputs or discovery evidence are invalid")


if __name__ == "__main__":
    main()
