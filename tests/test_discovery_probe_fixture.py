import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import pytest

from cvplay import discovery_probe_fixture as fixture, hybrid
from cvplay.discovery_probe_fixture import _contrast, _frame, _repeats, _visible_goal

ROOT = Path(__file__).resolve().parents[1]


def _invoke(directory, *args):
    return subprocess.run([sys.executable, "-B", "-m", "cvplay.cli", *args], cwd=directory,
                          env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True,
                          text=True, timeout=60, check=False)


def test_control_memory_fixture_uses_recorded_selector_and_same_profile_opt_out(tmp_path):
    completed = _invoke(tmp_path, "qualification-control-memory")
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["source"] == "built_in_offline_control_memory_fixture" and report["complete"]
    assert not any(report[k] for k in ("checkpoint_resume_verified", "process_restart_verified",
                                       "native_delivery_verified", "native_qualified", "promotion"))
    assert not (tmp_path / ".cv-play").exists()
    assert len(report["cases"]) == 4
    for binding in ("a", "w"):
        cases = [case for case in report["cases"] if case["productive_binding"] == binding]
        assert {tuple(case["arm_order"][2:]) for case in cases} == {
            ("scratch", "memory_reopened"), ("memory_reopened", "scratch")}
        assert {case["layout"] for case in cases} == {"left", "shifted"}
        for case in cases:
            arms = case["arms"]
            assert case["arm_order"][:2] == ["first", "opt_out"]
            assert all(arm["outcome"] == "success" and arm["model_requests"] == 0 and
                       arm["within_run_exact_repeats"] == 0 and arm["scheduler_elapsed_ms"] > 0 and
                       arm["stop"] == "visual stagnation after scoped taps" for arm in arms.values())
            assert case["treatment_valid"] and not case["invalid_treatment_reasons"]
            frozen = arms["first"]["committed_control_receipt"]
            assert len(frozen["session"]) == 32 and len(frozen["sha256"]) == 64
            assert arms["memory_reopened"]["matching_prior_sessions"] == arms["opt_out"]["matching_prior_sessions"] == 1
            assert arms["memory_reopened"]["expected_prior_sessions"] == arms["opt_out"]["expected_prior_sessions"] == 1
            assert arms["memory_reopened"]["prior_control_receipt"] == arms["opt_out"]["prior_control_receipt"] == frozen
            assert arms["memory_reopened"]["applied_prior_sessions"] == 1
            assert arms["memory_reopened"]["available_prior_hint_keys"] == arms["opt_out"]["available_prior_hint_keys"] == [binding]
            assert arms["memory_reopened"]["applied_prior_hint_keys"] == [binding]
            assert arms["opt_out"]["applied_prior_hint_keys"] == []
            assert arms["memory_reopened"]["prior_supported_taps"] > 0
            assert arms["opt_out"]["committed_control_receipt"] is None
            assert arms["memory_reopened"]["first_action"] == binding
            assert arms["memory_reopened"]["actions_to_goal"] == 3
            assert arms["memory_reopened"]["actions_total"] == 5
            assert arms["memory_reopened"]["first_arm_no_effect_repeats"] == 0
            for name in ("first", "scratch", "opt_out"):
                assert arms[name]["applied_prior_sessions"] == arms[name]["prior_supported_taps"] == 0
                assert arms[name]["matching_prior_sessions"] == int(name == "opt_out")
                assert arms[name]["expected_prior_sessions"] == int(name == "opt_out")
                assert arms[name]["first_action"] == "a"
                assert arms[name]["actions_to_goal"] == (4 if binding == "w" else 3)
                assert arms[name]["actions_total"] == (6 if binding == "w" else 5)
            assert arms["scratch"]["first_arm_no_effect_repeats"] == int(binding == "w")
            assert arms["opt_out"]["first_arm_no_effect_repeats"] == int(binding == "w")
    contrast = report["contrast"]
    assert contrast["first_arm_no_effect_repeats"] == dict(
        paired_successes=4, invalid_treatment_pairs=0, zero_baseline_pairs=2, scratch=2, memory_reopened=0, reduction_percent=100.0)
    assert contrast["first_arm_exact_repeats"] == dict(
        paired_successes=4, invalid_treatment_pairs=0, zero_baseline_pairs=0, scratch=14, memory_reopened=12, reduction_percent=14.29)
    assert contrast["actions_to_goal"] == contrast["first_arm_exact_repeats"]


def test_control_memory_fixture_refuses_an_operator_profile(tmp_path):
    requested = tmp_path / "existing-profile"
    requested.mkdir()
    sentinel = requested / "keep"
    sentinel.write_text("unchanged", encoding="utf-8")
    completed = _invoke(tmp_path, "--profile", str(requested), "qualification-control-memory")
    assert completed.returncode == 2 and "disposable profiles" in completed.stderr
    assert list(requested.iterdir()) == [sentinel] and sentinel.read_text(encoding="utf-8") == "unchanged"


def test_goal_oracle_reads_pixels_and_negative_repeats_require_unchanged_in_both_runs():
    assert not any(_visible_goal(_frame(stage, 0)) for stage in range(3))
    assert _visible_goal(_frame(3, 0))
    assert _repeats((("A", "a", True), ("B", "w", False)),
                    (("A", "a", False), ("B", "w", True))) == (2, 0)
    assert _repeats(None, (("A", "a", True),)) == (None, None)


def test_zero_denominator_is_not_zero_percent_and_missing_trial_is_not_a_success():
    counter = "first_arm_no_effect_repeats"
    cases = [{"treatment_valid": True, "arms": {"scratch": {counter: 0}, "memory_reopened": {counter: 0}}},
             {"treatment_valid": True, "arms": {"scratch": {counter: None}, "memory_reopened": {counter: 9}}},
             {"treatment_valid": False, "arms": {"scratch": {counter: 9}, "memory_reopened": {counter: 0}}}]
    assert _contrast(cases, counter) == dict(paired_successes=1, invalid_treatment_pairs=1,
                                             zero_baseline_pairs=1, scratch=0,
                                             memory_reopened=0, reduction_percent=None)


@pytest.mark.parametrize("cutoff", ("deadline", "proposal_age"))
def test_real_scheduler_censored_first_goal_retains_raw_result_but_excludes_treatment(monkeypatch, cutoff):
    clock = [1.]
    def now():
        return clock[0]
    def advance(duration):
        clock[0] += duration
    monkeypatch.setattr(hybrid, "time", SimpleNamespace(monotonic=now, sleep=advance))
    monkeypatch.setattr(fixture, "monotonic", now)

    triggered = []
    if cutoff == "deadline":
        original = fixture._ProbeGame.act
        def act(game, action):
            result = original(game, action)
            if not triggered and len(game.delivered) == 3:
                # The third actual tap on the first goal-reaching scenario
                # is delivered; the scheduler may not issue any more input.
                triggered.append(True)
                advance(fixture._LIMITS["seconds"])
            return result
        monkeypatch.setattr(fixture._ProbeGame, "act", act)
    else:
        original = fixture.Recording.event
        def event(recording, kind, **fields):
            original(recording, kind, **fields)
            if not triggered and kind == "action_request" and fields["step"] == 3:
                # Record the fourth request, then cross the freshness limit
                # before its real final admission. The first 3 are paired.
                triggered.append(True)
                advance(.6)
        monkeypatch.setattr(fixture.Recording, "event", event)

    report = fixture.measure_fixture()
    assert triggered == [True] and not report["complete"]
    case = report["cases"][0]
    arms = case["arms"]
    assert not case["treatment_valid"]
    assert {"first_censored", "first_receipt_missing", "memory_reopened_applied_prior_unmatched"} <= set(
        case["invalid_treatment_reasons"])
    first = arms["first"]
    assert first["outcome"] == "success" and first["actions_to_goal"] == first["actions_total"] == 3
    assert first["goal_recording_ms"] is not None and not first["run_complete"]
    assert first["committed_control_receipt"] is None
    assert first["dispatch_refusal"] == (None if cutoff == "deadline" else "proposal_age")
    assert first["refused_actions"] == int(cutoff == "proposal_age")
    assert arms["memory_reopened"]["matching_prior_sessions"] == arms["memory_reopened"]["applied_prior_sessions"] == 0
    assert arms["memory_reopened"]["expected_prior_sessions"] == 1
    assert arms["memory_reopened"]["actions_to_goal"] == 3
    assert all(c["treatment_valid"] for c in report["cases"][1:])
    assert {v["paired_successes"] for v in report["contrast"].values()} == {3}
    assert {v["invalid_treatment_pairs"] for v in report["contrast"].values()} == {1}



def test_missing_first_goal_after_natural_abstention_excludes_the_case(tmp_path, monkeypatch):
    original = fixture._ProbeGame.act
    first = []
    def suppress_only_first_goal(game, action):
        if not first:
            first.append(game)
        if game is first[0]:
            game.delivered.append(action.key)
            return fixture.Outcome()
        return original(game, action)
    monkeypatch.setattr(fixture._ProbeGame, "act", suppress_only_first_goal)

    case = fixture._trial(tmp_path, "left-a", "left", 0, "a", ("opt_out", "memory_reopened", "scratch"))
    assert case["arms"]["first"]["run_complete"] and case["arms"]["first"]["outcome"] == "failure"
    assert case["arms"]["first"]["committed_control_receipt"] is not None
    assert case["arms"]["scratch"]["outcome"] == case["arms"]["memory_reopened"]["outcome"] == "success"
    assert not case["treatment_valid"] and "first_goal_unverified" in case["invalid_treatment_reasons"]
    assert _contrast([case], "actions_to_goal")["paired_successes"] == 0


def test_receipt_identity_not_just_available_count_proves_first_recording(tmp_path, monkeypatch):
    original = fixture._arm
    arms = []
    def replace_frozen_session_id(root, productive, shift, use_memory):
        arm = original(root, productive, shift, use_memory)
        arms.append(arm)
        if len(arms) == 1:
            with sqlite3.connect(root / "knowledge.sqlite3") as db:
                db.execute("UPDATE native_control_observations SET session=?", ("e" * 32,))
        return arm
    monkeypatch.setattr(fixture, "_arm", replace_frozen_session_id)

    case = fixture._trial(tmp_path, "left-w", "left", 0, "w", ("opt_out", "scratch", "memory_reopened"))
    assert case["arms"]["opt_out"]["matching_prior_sessions"] == case["arms"]["memory_reopened"]["matching_prior_sessions"] == 1
    assert case["arms"]["memory_reopened"]["applied_prior_sessions"] == 1
    assert {"opt_out_prior_receipt_unmatched", "memory_reopened_prior_receipt_unmatched"} <= set(
        case["invalid_treatment_reasons"])
    assert not case["treatment_valid"] and _contrast([case], "actions_to_goal")["paired_successes"] == 0
