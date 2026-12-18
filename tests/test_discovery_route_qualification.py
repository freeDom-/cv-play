"""File-backed CLI and fail-closed scheduler coverage for the private fixture."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from cvplay.actions import action_dict
from cvplay.discovery_route_qualification import (
    _ACTIONS, _CAPS, _FIXTURE_OWNER, _QualificationGame, _QualificationRoute,
    _evaluate, _reject_reasoning, _train_fixture,
)
from cvplay.hybrid import run_hybrid


@pytest.fixture
def frozen(tmp_path):
    root = tmp_path / "disposable"
    candidate = _train_fixture(root)
    artifact = root / "frozen.json"
    artifact.write_bytes(candidate.data)
    return root, artifact, candidate.digest


@pytest.mark.parametrize(("fault", "reason", "attempts", "verified"), [
    ("wrong_history", "unexpected_before", 0, 0),
    ("stale_recapture", "route recapture proposal_age", 0, 0),
    ("changed_recapture", "route recapture visual_change", 0, 0),
    ("cancelled", "cancelled", 0, 0),
    ("refused_delivery", "delivery_not_confirmed", 1, 0),
    ("stale_postcondition", "stale route postcondition", 1, 0),
    ("wrong_postcondition", "unexpected_after", 1, 0),
])
def test_private_route_stops_without_fallback(frozen, fault, reason, attempts, verified):
    root, artifact, _ = frozen
    db = root / "knowledge.sqlite3"
    old = sha256(db.read_bytes()).digest(), sha256(artifact.read_bytes()).digest()
    report = _evaluate(*frozen, fault=fault)
    run = report["run"]
    assert run["stop"] == reason
    assert run["actions"] == attempts
    assert run["reasoning_requests"] == run["reasoning_actions"] == 0
    assert run["route_qualification"]["verified"] == verified
    assert run["route_qualification"]["status"] == "abstained"
    assert not report["passed"] and not report["goal_observed"] and not report["promotion"]
    assert (sha256(db.read_bytes()).digest(), sha256(artifact.read_bytes()).digest()) == old


def test_rejects_foreign_environment_reused_fixture_and_wrong_artifact_pin(frozen):
    root, artifact, digest = frozen

    class NativeLike:
        action_capabilities = _CAPS

        def observe(self):
            pytest.fail("A foreign environment must not be captured")

        def act(self, _action):
            pytest.fail("A foreign environment must not receive input")

        def close(self):
            pass

    game = _QualificationGame(_FIXTURE_OWNER)
    with pytest.raises(ValueError, match="digest mismatch"):
        _QualificationRoute(_FIXTURE_OWNER, game, root, artifact.read_bytes(), "0" * 64)
    with pytest.raises(ValueError, match="fixture-only"):
        _QualificationRoute(_FIXTURE_OWNER, NativeLike(), root, artifact.read_bytes(), digest)
    route = _QualificationRoute(_FIXTURE_OWNER, game, root, artifact.read_bytes(), digest)

    def evaluate(env, **options):
        return run_hybrid(env, (), _reject_reasoning, seconds=2, interval_ms=10,
                          max_age_ms=100, max_actions=2, max_requests=0,
                          session_mode="evaluate", _route_qualification=route, **options)

    with pytest.raises(ValueError, match="fixture-only"):
        evaluate(NativeLike())
    assert evaluate(game)["route_qualification"]["status"] == "complete"
    with pytest.raises(ValueError, match="fixture route scope"):
        evaluate(game)
    assert game._attempts == 2


def test_actual_cli_isolated_mixed_route_and_no_network(tmp_path):
    # Both the CLI and its fresh child inherit this check. A connection or
    # socket construction aborts the process even if a future worker tries
    # to swallow the error. This verifies no Python networking, not a sandbox.
    config = tmp_path / "startup"
    config.mkdir()
    (config / "sitecustomize.py").write_text(
        "import os, sys\n"
        "def no_socket(event, args):\n"
        "    if event.startswith('socket.'):\n"
        "        os._exit(79)\n"
        "sys.addaudithook(no_socket)\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        (str(config), str(Path(__file__).resolve().parents[1]), os.environ.get("PYTHONPATH", ""))))
    forbidden = subprocess.run([sys.executable, "-B", "-c", "import socket; socket.socket()"],
                               cwd=tmp_path, env=env, timeout=5)
    assert forbidden.returncode == 79
    cmd = [sys.executable, "-B", "-m", "cvplay.cli"]
    completed = subprocess.run(cmd + ["qualification-discovery-route"], cwd=tmp_path, env=env,
                               check=True, text=True, capture_output=True, timeout=20)
    report = json.loads(completed.stdout)
    assert report["passed"] and report["fresh_process"] and report["inputs_unchanged"]
    assert report["action_attempts"] == 2
    assert report["fixture_deliveries"] == [action_dict(a) for a in _ACTIONS]
    assert report["run"]["route_qualification"]["verified"] == 2 and report["goal_observed"]
    assert report["run"]["terminal"] and report["run"]["reasoning_requests"] == 0
    assert not any(report[k] for k in ("native", "game_qualified", "approved_for_play", "promotion"))
    assert [path.name for path in tmp_path.iterdir()] == ["startup"]
    denied = subprocess.run(cmd + ["--profile", str(tmp_path / "must-not-exist"),
                                  "qualification-discovery-route"], cwd=tmp_path, env=env,
                            text=True, capture_output=True, timeout=20)
    assert denied.returncode == 2 and "own disposable profile" in denied.stderr
    assert not (tmp_path / "must-not-exist").exists()
