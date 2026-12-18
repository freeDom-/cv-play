import json
import os
from pathlib import Path
import subprocess
import sys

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
            assert arms["memory_reopened"]["matching_prior_sessions"] == 1
            assert arms["memory_reopened"]["prior_supported_taps"] > 0
            assert arms["memory_reopened"]["first_action"] == binding
            assert arms["memory_reopened"]["actions_to_goal"] == 3
            assert arms["memory_reopened"]["actions_total"] == 5
            assert arms["memory_reopened"]["first_arm_no_effect_repeats"] == 0
            for name in ("first", "scratch", "opt_out"):
                assert arms[name]["matching_prior_sessions"] == arms[name]["prior_supported_taps"] == 0
                assert arms[name]["first_action"] == "a"
                assert arms[name]["actions_to_goal"] == (4 if binding == "w" else 3)
                assert arms[name]["actions_total"] == (6 if binding == "w" else 5)
            assert arms["scratch"]["first_arm_no_effect_repeats"] == int(binding == "w")
            assert arms["opt_out"]["first_arm_no_effect_repeats"] == int(binding == "w")
    contrast = report["contrast"]
    assert contrast["first_arm_no_effect_repeats"] == dict(
        paired_successes=4, zero_baseline_pairs=2, scratch=2, memory_reopened=0, reduction_percent=100.0)
    assert contrast["first_arm_exact_repeats"] == dict(
        paired_successes=4, zero_baseline_pairs=0, scratch=14, memory_reopened=12, reduction_percent=14.29)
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
    cases = [{"arms": {"scratch": {counter: 0}, "memory_reopened": {counter: 0}}},
             {"arms": {"scratch": {counter: None}, "memory_reopened": {counter: 9}}}]
    assert _contrast(cases, counter) == dict(paired_successes=1, zero_baseline_pairs=1, scratch=0,
                                             memory_reopened=0, reduction_percent=None)
