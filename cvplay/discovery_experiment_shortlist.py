"""Rank gaps in scoped discovery evidence without scheduling or sending input."""
from argparse import ArgumentParser
from pathlib import Path
import sqlite3

from .contextual_controls import MIN_RECORDINGS, _schedule
from .discovery_mechanics import inspect_mechanics
from .storage import canonical

MAX_SHORTLIST = 32
_REVIEW_COMPARISON = {"passive_change", "conflicting_observations",
                      "unknown_observation", "comparison_budget"}


def _candidate(hypothesis):
    comparison = hypothesis["control_comparison"]
    status = comparison["status"]
    observations = [row for outcome in hypothesis["outcomes"] for row in outcome["observations"]]
    recordings = {row["session"] for row in observations}

    reasons = []
    rank = 3
    if hypothesis["competing_visual_outcomes"]:
        reasons.append("competing_visual_outcomes")
        rank = 0
    if any(hypothesis["conflicting_reward_values"].values()):
        reasons.append("conflicting_attributed_reward_values")
        rank = 0

    active = None if status == "comparison_budget" else comparison["active_recordings"]
    passive = None if status == "comparison_budget" else comparison["baseline_recordings"]
    missing_active = missing_passive = None
    if status in _REVIEW_COMPARISON:
        reasons.append("review_" + status)
        rank = min(rank, 1)
    elif status == "insufficient_repeats":
        missing_active = max(0, MIN_RECORDINGS - active)
        missing_passive = max(0, MIN_RECORDINGS - passive)
        if missing_active:
            reasons.append("missing_matched_action_recordings")
        if missing_passive:
            reasons.append("missing_matched_no_action_recordings")
        rank = min(rank, 2)
    if len(recordings) == 1:
        reasons.append("single_recording_context")
    if not reasons:
        return None

    action = hypothesis["action"]
    tie_break = (rank, -((missing_active or 0) + (missing_passive or 0)),
                 hypothesis["frame"], hypothesis["history"], canonical(action))
    return tie_break, dict(
        frame=hypothesis["frame"], history=hypothesis["history"], recorded_action=action,
        reasons=reasons, source_recordings=len(recordings),
        source_steps=[dict(session=row["session"], step=row["step"]) for row in observations],
        distinct_recorded_outcomes=len(hypothesis["outcomes"]), comparison_status=status,
        matched_action_recordings=active, matched_no_action_recordings=passive,
        missing_matched_action_recordings=missing_active,
        missing_matched_no_action_recordings=missing_passive,
    )


def shortlist_experiments(root, sessions, *, control_offsets_ms, limit=8):
    """Rank observation and coverage gaps, not candidate actions to execute."""
    if type(limit) is not int or not 1 <= limit <= MAX_SHORTLIST:
        raise ValueError(f"Expected shortlist limit from 1 to {MAX_SHORTLIST}")
    # Reuse the ledger's settled-clock validation; a missing schedule is not
    # evidence of a coverage gap.
    _schedule(control_offsets_ms)
    report = inspect_mechanics(root, sessions, control_offsets_ms=control_offsets_ms)
    candidates = []
    for hypothesis in report["hypotheses"]:
        candidate = _candidate(hypothesis)
        if candidate is not None:
            candidates.append(candidate)
    candidates.sort(key=lambda item: item[0])
    return dict(
        schema_version=1, scope=report["scope"], state_encoder=report["state_encoder"],
        sources=report["sources"], control_offsets_ms=control_offsets_ms,
        eligible_hypotheses=len(candidates), shortlist=[row for _, row in candidates[:limit]],
        authority="descriptive_only", execution_ready=False, causal=False, promotion=False,
    )


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--sessions", required=True, nargs="+")
    parser.add_argument("--control-offsets-ms", required=True, nargs="+", type=int)
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args(argv)
    try:
        report = shortlist_experiments(args.profile, args.sessions,
                                       control_offsets_ms=tuple(args.control_offsets_ms), limit=args.limit)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(canonical(report))


if __name__ == "__main__":
    main()
