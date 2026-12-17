import json
import subprocess
import sys

import pytest

from cvplay.discovery_retest import measure, template

BUILD = "a" * 40


def trial(n, outcome, actions, repeat):
    return dict(outcome=outcome, session=f"{n:032x}",
                cost=dict(actions=actions, repeated_probes=repeat, model_requests=0,
                          elapsed_ms=actions * 20))


def completed():
    report = template(BUILD, "fixture")
    p, q = report["pairs"]
    p["trials"] = dict(first=trial(1, "success", 8, 4), resumed=trial(2, "success", 4, 1),
                       scratch=trial(3, "success", 9, 5))
    q["trials"].update(first=trial(4, "failure", 9, 3), resumed=trial(5, "unknown", 3, 0))
    return report


def test_paired_costs_are_separate_and_outcomes_are_preserved():
    result = measure(completed())
    assert result["native_qualified"] is result["evidence_verified"] is False
    marble, rogue = (result["cases"][case] for case in ("marble-age-183", "roguelike-184"))
    initial = marble["first_vs_resumed"]
    assert initial["total_change"] == dict(actions=-4, repeated_probes=-3, model_requests=0, elapsed_ms=-80)
    assert initial["repeat_probe_reduction_percent"] == 75
    assert marble["scratch_vs_resumed"]["repeat_probe_reduction_percent"] == 80
    assert rogue["first_vs_resumed"]["outcome_pairs"]["failure"]["unknown"] == 1
    assert rogue["first_vs_resumed"]["repeat_probe_reduction_percent"] is None
    assert rogue["scratch_vs_resumed"]["excluded_unrun_pairs"] == 1
    assert rogue["scratch_vs_resumed"]["total_change"] is None


def test_blank_native_pack_cannot_qualify_any_case():
    report = template(BUILD, "windows")
    assert report["source"] == "operator_capture"
    assert all(case["status"] == "not_run" for case in measure(report)["cases"].values())


@pytest.mark.parametrize("defect", ["reuse", "boolean", "over_budget", "invalid_backend", "unrun_cost", "without_first"])
def test_malformed_pairs_are_refused(defect):
    report = completed()
    p = report["pairs"][0]["trials"]
    if defect == "reuse":
        p["scratch"]["session"] = p["first"]["session"]
    elif defect == "boolean":
        p["scratch"]["cost"]["actions"] = True
    elif defect == "over_budget":
        p["scratch"]["cost"]["actions"] = 31
    elif defect == "invalid_backend":
        report["backend"] = "windows"
    elif defect == "unrun_cost":
        p["scratch"]["outcome"] = "not_run"
    else:
        p["first"] = dict(outcome="not_run", session=None, cost=None)
    with pytest.raises(ValueError):
        measure(report)


def test_cli_template_and_measure(tmp_path):
    cmd = [sys.executable, "-m", "cvplay.discovery_retest"]
    pack = subprocess.check_output([*cmd, "template", "--build", BUILD, "--backend", "windows"], text=True)
    file = tmp_path / "report.json"
    file.write_text(pack, encoding="utf-8")
    measured = json.loads(subprocess.check_output([*cmd, "measure", str(file)], text=True))
    assert measured["source"] == "operator_capture"
    assert not measured["native_qualified"]
    file.write_text('{"schema_version":1,"schema_version":2}', encoding="utf-8")
    error = subprocess.run([*cmd, "measure", str(file)], text=True, capture_output=True)
    assert error.returncode == 2 and "duplicate JSON key" in error.stderr
