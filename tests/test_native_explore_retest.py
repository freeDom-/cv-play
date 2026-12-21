from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from cvplay import native_explore_retest as retest


def summary(matching=2, profile=4, *, opt_in=True, state="complete", actions=2,
            persistence="committed", eligible=True, cancel=False, watchdog=False):
    return dict(schema_version=1, source="dashboard_native_retest_summary",
                mode="explore", backend="windows", state=state, app_version="0.26.0",
                cancel_requested=cancel, watchdog_stop=watchdog, recording_complete=None,
                actions=actions, control_memory=dict(
                    opt_in=opt_in, persistence=persistence, commit_eligible=eligible,
                    matching_prior_sessions=matching, profile_prior_sessions=profile,
                    prior_eligible_keys=1 if opt_in else None,
                    observed_tap_keys=1 if opt_in else None, prior_supported_taps=1 if opt_in else 0))


def scenario():
    return dict(first=summary(), resumed=summary(3, 5),
                opt_out=summary(None, None, opt_in=False, persistence=None, eligible=None),
                after_opt_out=summary(4, 6),
                interrupted=summary(None, None, state="cancelled", cancel=True,
                                    persistence=None, eligible=None),
                after_interrupted=summary(5, 7))


def test_counter_chain_keeps_nulls_and_never_qualifies():
    runs = scenario()
    runs["resumed"]["capture_region"] = "PRIVATE_CROP"
    runs["resumed"]["control_memory"]["key_names"] = ["PRIVATE_KEY"]
    runs["first"]["physical_restart_verified"] = True
    runs["interrupted"]["game_delivery_verified"] = True
    result = retest.compare(runs)
    assert all(c == dict(status="consistent", reason="one_expected_addition", expected_delta=1,
                         matching_prior_sessions_delta=1, profile_prior_sessions_delta=1)
               for c in result["checks"].values())
    assert result["runs"]["opt_out"]["control_memory"]["matching_prior_sessions"] is None
    assert result["runs"]["opt_out"]["control_memory"]["prior_supported_taps"] == 0
    assert result["runs"]["first"]["recording_complete"] is None
    assert all(value is False for key, value in result.items() if key.endswith(("verified", "qualified")))
    assert "PRIVATE" not in json.dumps(result)


def test_partial_and_insufficient_observations_are_not_zero_or_success():
    first = summary()
    checks = retest.compare({"first": first})["checks"]
    assert checks["resumed_prior_counts"] == {"status": "not_measured", "missing": ["resumed"]}
    resumed = summary(None, 5)
    result = retest.compare({"first": first, "resumed": resumed})
    assert result["checks"]["resumed_prior_counts"] == dict(status="inconclusive", reason="prior_counts_unavailable")
    first["app_version"] = None
    assert retest.compare({"first": first, "resumed": resumed})["checks"]["resumed_prior_counts"]["reason"] == (
        "version_unavailable")


@pytest.mark.parametrize(
    ("arm", "change", "check", "status", "reason"), [
        ("first", {"persistence": "already_committed"}, "resumed_prior_counts", "inconclusive",
         "earlier_fresh_commit_not_reported"),
        ("first", {"persistence": "capacity"}, "resumed_prior_counts", "inconclusive",
         "earlier_fresh_commit_not_reported"),
        ("first", {"persistence": "failed"}, "resumed_prior_counts", "inconclusive",
         "earlier_fresh_commit_not_reported"),
        ("after_opt_out", {"matching_prior_sessions": 3}, "post_opt_out_prior_counts", "inconsistent",
         "unexpected_count_change"),
        ("after_opt_out", {"profile_prior_sessions": 7}, "post_opt_out_prior_counts", "inconsistent",
         "unexpected_count_change"),
        ("after_opt_out", {"opt_in": False}, "post_opt_out_prior_counts", "inconclusive",
         "later_opted_in_load_not_reported"),
        ("opt_out", {"opt_in": True}, "post_opt_out_prior_counts", "inconclusive",
         "completed_nonempty_opt_out_not_reported"),
        ("interrupted", {"opt_in": False}, "post_interruption_prior_counts", "inconclusive",
         "opted_in_interruption_not_reported"),
        ("interrupted", {"persistence": "committed"}, "post_interruption_prior_counts", "inconsistent",
         "unexpected_intervening_commit_report"),
    ],
)
def test_counter_check_distinguishes_drift_and_missing_prerequisites(arm, change, check, status, reason):
    runs = scenario()
    runs[arm]["control_memory"].update(change)
    result = retest.compare(runs)["checks"][check]
    assert (result["status"], result["reason"]) == (status, reason)


def test_completed_run_needs_positive_evidence_and_interrupted_run_can_have_no_report():
    runs = scenario()
    runs["opt_out"].update(actions=0)
    runs["first"].update(recording_complete=False)
    runs["interrupted"].update(state="failed", cancel_requested=False, watchdog_stop=True)
    checks = retest.compare(runs)["checks"]
    assert checks["resumed_prior_counts"]["status"] == "inconclusive"
    assert checks["post_opt_out_prior_counts"]["status"] == "inconclusive"
    assert checks["post_interruption_prior_counts"]["status"] == "consistent"


@pytest.mark.parametrize(("actions", "reason"), [
    (0, "interrupted_before_reported_action"),
    (None, "interrupted_action_count_unavailable"),
])
def test_interrupt_arm_requires_a_reported_action(actions, reason):
    runs = scenario()
    runs["interrupted"].update(actions=actions)
    runs["interrupted"]["control_memory"].update(observed_tap_keys=None, prior_supported_taps=None)
    assert retest.compare(runs)["checks"]["post_interruption_prior_counts"] == dict(
        status="inconclusive", reason=reason)


def test_rejects_mixed_exports_and_malformed_counters():
    for field, invalid in (("app_version", "0.25.0"), ("backend", "linux-x11"), ("mode", "model"),
                           ("schema_version", True), ("actions", True), ("state", "running")):
        first, resumed = summary(), summary(3, 5)
        resumed[field] = invalid
        with pytest.raises(ValueError):
            retest.compare(dict(first=first, resumed=resumed))
    for field, invalid in (("matching_prior_sessions", 5), ("profile_prior_sessions", 1.0),
                           ("prior_supported_taps", 3), ("commit_eligible", 1), ("persistence", "PRIVATE")):
        first = summary()
        first["control_memory"][field] = invalid
        with pytest.raises(ValueError) as error:
            retest.compare(dict(first=first))
        assert "PRIVATE" not in str(error.value)


def _cli(*args):
    return subprocess.run([sys.executable, "-B", "-m", "cvplay.native_explore_retest", *args],
                          capture_output=True, text=True, timeout=60)


def test_cli_uses_only_input_exports(tmp_path):
    paths = {}
    args = []
    for arm, row in scenario().items():
        path = tmp_path / (arm + ".json")
        payload = json.dumps(row).encode()
        path.write_bytes(payload)
        paths[path] = payload
        args += ["--" + arm.replace("_", "-"), str(path)]
    out = _cli(*args)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["checks"]["post_interruption_prior_counts"]["status"] == "consistent"
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == paths


@pytest.mark.parametrize("data", [b'{"PRIVATE": 1, "PRIVATE": 2}', b'{"value": NaN}', b"\xff",
                                  b" " * retest.MAX_BYTES + b"{}",
                                  b"[" * 12000 + b"]", b'{"schema_version": 1}'])
def test_bad_files_are_rejected_without_echoing_content_or_path(tmp_path, data):
    path = tmp_path / "PRIVATE_summary.json"
    path.write_bytes(data)
    out = _cli("--first", str(path))
    assert out.returncode == 2 and not out.stdout
    assert "PRIVATE" not in out.stderr


def test_directory_is_rejected(tmp_path):
    out = _cli("--first", str(tmp_path))
    assert out.returncode == 2 and not out.stdout


@pytest.mark.skipif(shutil.which("node") is None, reason="Node unavailable for shipped dashboard projector check")
def test_cli_accepts_export_from_shipped_dashboard_projector(tmp_path):
    script = (Path(__file__).resolve().parents[1] / "cvplay" / "webui" / "app.js").read_text(encoding="utf-8")
    projector = script[script.index("function nativeRetestSummary("):script.index("let liveRetestSetup=")]
    capture = '''(matching) => nativeRetestSummary(
      {id:"id", kind:"native-explore", state:"complete", cancel_requested:false,
       result:{actions:2, watchdog_stop:false, exploration:{prior_supported_taps:0},
        control_observations:{persistence:"committed", commit_eligible:true,
          matching_prior_sessions:matching, profile_prior_sessions:matching+1,
          prior_eligible_keys:[], session_counts:{w:[2,2]}}}},
      {job:"id", mode:"explore", backend:"windows",controlOptIn:true}, "v0.26.0")
    '''
    code = projector + "\nconst sample = " + capture + """
      const precapture = nativeRetestSummary(
        {id:"id", kind:"native-explore", state:"cancelled", cancel_requested:true,
         result:{stop:"cancelled before capture",actions:0,native_delivery_verified:false}},
        {job:"id", mode:"explore", backend:"windows",controlOptIn:true}, "v0.26.0");
      console.log(JSON.stringify([sample(0), sample(1), precapture]));
    """
    # Keep the generated input off the Windows command line and allow
    # startup on loaded hosted runners without leaving the test unbounded.
    script_path = tmp_path / "dashboard-retest-projector.cjs"
    script_path.write_text(code, encoding="utf-8")
    rows = json.loads(subprocess.check_output(["node", str(script_path)], timeout=60))
    first, resumed = tmp_path / "first.json", tmp_path / "resumed.json"
    first.write_text(json.dumps(rows[0]), encoding="utf-8")
    resumed.write_text(json.dumps(rows[1]), encoding="utf-8")
    out = _cli("--first", str(first), "--resumed", str(resumed))
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["checks"]["resumed_prior_counts"]["status"] == "consistent"

    assert rows[2]["stop"] == "cancelled before capture" and rows[2]["actions"] == 0
    runs = scenario()
    runs["interrupted"] = rows[2]
    args = []
    for arm, row in runs.items():
        path = tmp_path / (arm + ".json")
        path.write_text(json.dumps(row), encoding="utf-8")
        args += ["--" + arm.replace("_", "-"), str(path)]
    out = _cli(*args)
    assert out.returncode == 0, out.stderr
    checks = json.loads(out.stdout)["checks"]
    assert checks["post_interruption_prior_counts"] == dict(
        status="inconclusive", reason="interrupted_before_reported_action")
