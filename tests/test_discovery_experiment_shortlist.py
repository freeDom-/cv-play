import json

import pytest

from cvplay.contextual_controls import ContextualControlMemory, ControlContext, ControlTrial
from cvplay.discovery_experiment_shortlist import main, shortlist_experiments
from cvplay.discovery_states import ORIGIN, VERSION
from test_discovery_mechanics import A, ACTION, B, CAPS, OFFSETS, S1, S2, add_evidence, database


def shortlist(sessions, **kwargs):
    return shortlist_experiments("unused", sessions, control_offsets_ms=OFFSETS, **kwargs)


def controls(profile, *, passive=None):
    memory = ContextualControlMemory(profile, CAPS, None, game="test",
                                     capture_size=(1920, 1080), encoder=VERSION)
    context = ControlContext(A, ORIGIN)
    for n in (1, 2):
        trials = [ControlTrial(context, ACTION, OFFSETS, (B, B))]
        if passive is not None:
            trials.append(ControlTrial(context, None, OFFSETS, passive))
        memory.commit(f"{n:064x}", trials)


def test_cli_prioritizes_contradictions_and_reports_bounded_results(database, capsys):
    db, _ = database
    add_evidence(db, S1, (A,), twice=True)
    add_evidence(db, S2, (B,))
    expected = shortlist([S1, S2], limit=1)
    main(["--profile", "unused", "--sessions", S2, S1,
          "--control-offsets-ms", "100", "200", "--limit", "1"])
    assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(expected))
    assert expected["eligible_hypotheses"] == 2
    first, = expected["shortlist"]
    assert first["reasons"][0] == "competing_visual_outcomes"
    assert first["source_recordings"] == 2 and first["distinct_recorded_outcomes"] == 2
    assert first["source_steps"] == [dict(session=S1, step=0), dict(session=S2, step=0)]
    assert expected["authority"] == "descriptive_only"
    assert not any(expected[k] for k in ("execution_ready", "causal", "promotion"))


def test_exact_matched_active_evidence_identifies_only_the_passive_gap(database):
    db, profile = database
    add_evidence(db, S1, (B,))
    controls(profile)
    entry, = shortlist([S1])["shortlist"]
    assert entry["comparison_status"] == "insufficient_repeats"
    assert "missing_matched_action_recordings" not in entry["reasons"]
    assert "missing_matched_no_action_recordings" in entry["reasons"]
    assert entry["missing_matched_action_recordings"] == 0
    assert entry["missing_matched_no_action_recordings"] == 2

    other, = shortlist_experiments("unused", [S1], control_offsets_ms=(200, 400))["shortlist"]
    assert other["missing_matched_action_recordings"] == 2


def test_ambiguous_passive_observations_do_not_imply_more_trials(database):
    db, profile = database
    add_evidence(db, S1, (B,))
    controls(profile, passive=(A, B))
    entry, = shortlist([S1])["shortlist"]
    assert entry["comparison_status"] == "passive_change"
    assert entry["reasons"] == ["review_passive_change", "single_recording_context"]
    assert entry["missing_matched_action_recordings"] is None
    assert entry["missing_matched_no_action_recordings"] is None


def test_no_gap_when_recorded_outcome_agrees_and_both_conditions_supported(database):
    db, profile = database
    add_evidence(db, S1, (B,))
    add_evidence(db, S2, (B,), source="visual_proxy", reward=0)
    controls(profile, passive=(A, A))
    report = shortlist([S1, S2])
    assert report["shortlist"] == [] and report["eligible_hypotheses"] == 0


def test_comparison_budget_does_not_report_authoritative_zero_counts(database, monkeypatch):
    db, profile = database
    add_evidence(db, S1, (B,))
    controls(profile, passive=(A, A))
    monkeypatch.setattr("cvplay.contextual_controls.MAX_QUERY_TRIALS", 1)
    entry, = shortlist([S1])["shortlist"]
    assert entry["comparison_status"] == "comparison_budget"
    assert entry["matched_action_recordings"] is None
    assert entry["matched_no_action_recordings"] is None


def test_refuses_stale_scope_and_missing_schedule(database):
    db, _ = database
    add_evidence(db, S1, (B,), stale=True)
    with pytest.raises(ValueError, match="not indexed"):
        shortlist([S1])
    with pytest.raises(ValueError, match="sampling schedule"):
        shortlist_experiments("unused", [S1], control_offsets_ms=None)
    with pytest.raises(ValueError, match="shortlist limit"):
        shortlist([S1], limit=33)
