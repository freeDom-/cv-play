"""Compare sanitized native Explore retest summaries without opening a profile."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import stat

ARMS = ("first", "resumed", "opt_out", "after_opt_out", "interrupted", "after_interrupted")
MAX_BYTES = 16 * 1024
_COUNTERS = ("matching_prior_sessions", "profile_prior_sessions", "prior_eligible_keys",
             "observed_tap_keys", "prior_supported_taps")
_PERSISTENCE = ("committed", "already_committed", "capacity", "empty", "skipped", "failed")


def _project(raw):
    if (type(raw) is not dict or type(raw.get("schema_version")) is not int or
            raw["schema_version"] != 1 or raw.get("source") != "dashboard_native_retest_summary" or
            raw.get("mode") != "explore" or raw.get("backend") not in ("windows", "linux-x11") or
            raw.get("state") not in ("complete", "cancelled", "failed")):
        raise ValueError("expected a schema 1 native Explore dashboard retest summary")
    version = raw["app_version"]
    if version is not None and (type(version) is not str or
                                re.fullmatch(r"[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}", version) is None):
        raise ValueError("invalid app version")
    memory = raw["control_memory"]
    if type(memory) is not dict or type(memory.get("opt_in")) is not bool:
        raise ValueError("missing or invalid Explore opt-in")
    projected = {k: memory[k] for k in ("opt_in", "persistence", "commit_eligible", *_COUNTERS)}
    if projected["persistence"] is not None and projected["persistence"] not in _PERSISTENCE:
        raise ValueError("invalid persistence status")
    flags = {k: raw[k] for k in ("cancel_requested", "watchdog_stop", "recording_complete")}
    if any(v is not None and type(v) is not bool for v in (*flags.values(), projected["commit_eligible"])):
        raise ValueError("invalid completion or commit flag")
    actions = raw["actions"]
    for count in (actions, *(projected[k] for k in _COUNTERS)):
        if count is not None and (type(count) is not int or not 0 <= count <= 1_000_000):
            raise ValueError("invalid action or control counter")
    matching, profile = (projected[k] for k in _COUNTERS[:2])
    if matching is not None and profile is not None and matching > profile:
        raise ValueError("matching count exceeds profile count")
    reported_key_counts = (projected["prior_supported_taps"], projected["observed_tap_keys"])
    if actions is not None and any(v is not None and v > actions for v in reported_key_counts):
        raise ValueError("observed controls exceed action count")
    return dict(app_version=version, backend=raw["backend"], state=raw["state"], actions=actions,
                **flags, control_memory=projected)


def _clean(row):
    # A successful v1 export can omit recording_complete; persistence is a
    # separate field. Explicit incomplete/cancelled runs never count as clean.
    return (row["state"] == "complete" and row["cancel_requested"] is False and
            row["watchdog_stop"] is False and row["recording_complete"] is not False)


def _fresh_commit(row):
    mem = row["control_memory"]
    return (_clean(row) and mem["opt_in"] and mem["persistence"] == "committed" and
            mem["commit_eligible"] is True and (mem["observed_tap_keys"] or 0) > 0)


def _check(before, after, *, opt_out=None, interrupted=None):
    if any(row["app_version"] is None for row in (before, after, opt_out, interrupted) if row is not None):
        return dict(status="inconclusive", reason="version_unavailable")
    if not _fresh_commit(before):
        return dict(status="inconclusive", reason="earlier_fresh_commit_not_reported")
    mid = opt_out if opt_out is not None else interrupted
    if mid is not None:
        mem = mid["control_memory"]
        if mem["persistence"] in ("committed", "already_committed"):
            return dict(status="inconsistent", reason="unexpected_intervening_commit_report")
        if opt_out is not None and (mem["opt_in"] or not _clean(mid) or (mid["actions"] or 0) == 0):
            return dict(status="inconclusive", reason="completed_nonempty_opt_out_not_reported")
        if interrupted is not None:
            if not mem["opt_in"] or not (
                    mid["state"] == "cancelled" or mid["cancel_requested"] is True or mid["watchdog_stop"] is True):
                return dict(status="inconclusive", reason="opted_in_interruption_not_reported")
            if mid["actions"] is None:
                return dict(status="inconclusive", reason="interrupted_action_count_unavailable")
            if mid["actions"] == 0:
                return dict(status="inconclusive", reason="interrupted_before_reported_action")
    if not after["control_memory"]["opt_in"]:
        return dict(status="inconclusive", reason="later_opted_in_load_not_reported")
    left = [before["control_memory"][k] for k in _COUNTERS[:2]]
    right = [after["control_memory"][k] for k in _COUNTERS[:2]]
    if any(v is None for v in left + right):
        return dict(status="inconclusive", reason="prior_counts_unavailable")
    scope_delta, profile_delta = (r - l for l, r in zip(left, right))
    # Both reads happen before their own commits. The one expected addition in
    # the gap is the earlier opted-in run; the intervening arm must add none.
    consistent = scope_delta == profile_delta == 1
    return dict(status="consistent" if consistent else "inconsistent",
                reason="one_expected_addition" if consistent else "unexpected_count_change",
                expected_delta=1, matching_prior_sessions_delta=scope_delta,
                profile_prior_sessions_delta=profile_delta)


def compare(summaries):
    """Project summaries and compare pre-commit counts in operator-named roles."""
    if "first" not in summaries or set(summaries) - set(ARMS):
        raise ValueError("expected a first summary and known retest roles")
    try:
        runs = {arm: _project(summaries[arm]) for arm in ARMS if arm in summaries}
    except KeyError:
        raise ValueError("missing native Explore summary field") from None
    if len({r["backend"] for r in runs.values()}) != 1:
        raise ValueError("mixed native backends cannot be compared")
    if len({r["app_version"] for r in runs.values()} - {None}) > 1:
        raise ValueError("mixed app versions cannot be compared")

    def check_roles(*roles, **kw):
        needed = set(roles) | set(kw.values())
        if needed - runs.keys():
            return dict(status="not_measured", missing=[arm for arm in ARMS if arm in needed - runs.keys()])
        return _check(*(runs[k] for k in roles), **{k: runs[v] for k, v in kw.items()})

    out = dict(resumed_prior_counts=check_roles("first", "resumed"),
               post_opt_out_prior_counts=check_roles("resumed", "after_opt_out", opt_out="opt_out"),
               post_interruption_prior_counts=check_roles("after_opt_out", "after_interrupted",
                                                          interrupted="interrupted"))
    return dict(schema_version=1, source="native_explore_summary_comparison", runs=runs, checks=out,
                exact_build_verified=False, scope_verified=False, session_identity_verified=False,
                physical_restart_verified=False, game_delivery_verified=False, native_qualified=False)


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _constant(_):
    raise ValueError("invalid JSON constant")


def _open_readonly(path, flags):
    return os.open(path, flags | getattr(os, "O_NONBLOCK", 0))


def _read(path):
    if not path.is_file():
        raise ValueError("expected a regular summary file")
    with open(path, "rb", opener=_open_readonly) as stream:
        mode = os.fstat(stream.fileno()).st_mode
        if not stat.S_ISREG(mode):
            raise ValueError("expected a regular summary file")
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("summary exceeds byte limit")
    return json.loads(data.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_constant)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ARMS:
        parser.add_argument("--" + arm.replace("_", "-"), type=Path, required=arm == "first",
                            metavar="SUMMARY")
    args = parser.parse_args(argv)
    summaries = {}
    for arm, path in vars(args).items():
        if path is not None:
            try:
                summaries[arm] = _read(path)
            except (OSError, ValueError, RecursionError):
                parser.error(f"{arm}: expected a valid bounded UTF-8 JSON summary")
    try:
        result = compare(summaries)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
