from hashlib import sha256
from pathlib import Path
import json
import subprocess
import sys

from PIL import Image
import pytest

from cvplay.hybrid import run_hybrid
from cvplay.knowledge_library import environments
from cvplay.live_learning import LearningLedger, RegionLearner
from cvplay.live_learning_evaluation import evaluate
from cvplay.live_learning_run import run
from cvplay.mixed_menu_fixture import GAME, UNKNOWN_SEED, RelocatedMenuPuzzle
from cvplay.storage import Profile, Recording, canonical


TRAIN = tuple(range(320000000, 320000006))
HOLDOUT = tuple(range(720000000, 720000004))
CAPS = RelocatedMenuPuzzle.action_capabilities
# Each invocation starts a distinct process and refuses any attempted socket
# creation/use, independently of the scheduler's reported reasoning count.
OFFLINE_CLI = """import sys
def offline(event, args):
    if event.startswith("socket."):
        raise RuntimeError("offline fixture forbids sockets")
sys.addaudithook(offline)
from cvplay.cli import main
main()
"""


def _cli(root, command, *args):
    result = subprocess.run(
        [sys.executable, "-c", OFFLINE_CLI, "--profile", str(root), command,
         "--game", GAME, "--variant", "mixed-v2", "--authorize", *args],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _events(path):
    events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
    conf, = (e for e in events if e["event"] == "configuration")
    assert conf["max_requests"] == 0
    end = events[-1]
    assert end["event"] == "session_end"
    assert end["reasoning_requests"] == end["reasoning_actions"] == 0
    assert "native_dispatch" not in end and end["promotion"] is False
    return events


def _frame(path, filename, point):
    data = (path / filename).read_bytes()
    assert filename == sha256(data).hexdigest() + ".png"
    with Image.open(path / filename) as image:
        return image.getpixel(point)


def _goal(path, events):
    outcome = [e for e in events if e["event"] == "action_result"]
    achieved = bool(outcome and _frame(path, outcome[-1]["after"], (159, 3)) == (190, 242, 80))
    assert events[-1]["terminal"] is achieved
    return achieved


def _never_reason(_):
    raise AssertionError("reasoner must not be used by the offline qualification")


def _local(seed, recording, policy):
    env = RelocatedMenuPuzzle()
    env.reset(seed)
    report = run_hybrid(
        env, (), _never_reason, max_actions=16, max_requests=0, seconds=3,
        expected_capabilities=CAPS, recording=recording, reward_policy=policy,
    )
    recording.event("session_end", steps=report["actions"], **report)
    return report


def test_relocated_mixed_menu_resumes_and_freezes_without_network(tmp_path):
    root = tmp_path / "qualification"
    first, resumed = (
        _cli(root, "learn-live-offline", "--authorize-learning", "--seconds", "10",
             "--episodes", str(count), "--max-actions", "32")
        for count in (2, 4)
    )
    assert first["learning_after"] == resumed["learning_before"]
    episodes = first["episodes"] + resumed["episodes"]
    assert tuple(e["seed"] for e in episodes if e["committed"]) == TRAIN
    assert sum(e["actions"] for e in episodes) == 29

    profile = Profile(root)
    ledger = LearningLedger(profile, GAME, CAPS, read_only=True, variant="mixed-v2")
    snapshot = ledger.snapshot()
    seen = ledger.training_frames()
    assert {row[-1] for row in snapshot[0]} == set(TRAIN)
    assert snapshot[1]["qualified_rules"] == 4
    for ep in episodes:
        _events(root / "sessions" / ep["session"])

    result = _cli(root, "evaluate-live-offline", "--episodes", "4", "--steps", "16")
    assert tuple(result["holdout_seeds"]) == HOLDOUT
    assert result["completed_pairs"] == 4 and result["holdout_evaluated"]
    assert result["learning_snapshot"] == sha256(canonical(snapshot[0]).encode()).hexdigest()
    assert result["http_requests"] == 0 and not result["network_authorized"]
    assert not result["native_desktop"] and not result["automatic_promotion"]
    assert result["training_frame_overlap"]["frozen"] == {"initial_frames": 0, "action_frames": 4}
    assert [result["metrics"][a]["actions"] for a in ("exploration", "frozen")] == [32, 16]

    for seed, baseline, frozen in zip(HOLDOUT, result["results"]["exploration"],
                                      result["results"]["frozen"], strict=True):
        assert baseline["seed"] == frozen["seed"] == seed
        assert baseline["initial_frame"] == frozen["initial_frame"]
        for arm, expected in ((baseline, False), (frozen, True)):
            path = root / "sessions" / arm["session"]
            events = _events(path)
            assert _goal(path, events) is expected
            if expected:
                trace = arm["trace"]
                assert [e["kind"] for e in trace] == ["click", "tap", "tap", "click"]
                assert [e["key"] for e in trace[1:3]] == ["escape", "enter"]
                assert trace[0]["before"] == trace[1]["after"] == trace[2]["before"]
                assert [e["before"] in seen[1] for e in trace] == [False, True, False, False]
                assert all(e["reward"] == 1 for e in trace)
                # Independent pixel checks of the clicked relocated centers.
                requests = [e for e in events if e["event"] == "action_request"]
                for click, color in zip(requests[::3], ((245, 214, 44), (45, 222, 230)), strict=True):
                    x, y = click["action"]["point"]
                    assert _frame(path, click["before"], (int(x * 319), int(y * 239))) == color

    # An empty learner can use rewards within one episode, but the episode's
    # staged evidence is never persisted or fed to another seed or the frozen arm.
    cold_actions = []
    for seed, held in zip(HOLDOUT, result["results"]["frozen"], strict=True):
        tape = Recording(tmp_path / "ephemeral", terminal_reserve=8192)
        report = _local(seed, tape, RegionLearner(CAPS, variant="mixed-v2"))
        events = _events(tape.path)
        initial, = (e for e in events if e["event"] == "initial_observation")
        assert initial["frame"] == held["initial_frame"] + ".png"
        assert _goal(tape.path, events)
        cold_actions.append(report["actions"])
    assert cold_actions == [9] * 4

    tape = Recording(tmp_path / "ephemeral", terminal_reserve=8192)
    unknown = _local(UNKNOWN_SEED, tape, ledger.learner(frozen=True))
    events = _events(tape.path)
    assert unknown["actions"] == 0 and not _goal(tape.path, events)
    assert unknown["learning"]["abstention_code"] == "no_qualified_rule"
    assert not any(e["event"] in ("action_request", "action_result") for e in events)
    assert ledger.snapshot() == snapshot and ledger.training_frames() == seen
    assert profile.champion() == (None, [])


def test_relocated_menu_eligibility_is_exact_cli_mixed_only(tmp_path):
    assert GAME not in environments()
    profile = Profile(tmp_path / "profile")
    for args in (
        {"authorize": True, "authorize_learning": False, "variant": "mixed-v2"},
        {"authorize": True, "authorize_learning": True, "variant": "mixed-v2", "workflow": "dashboard"},
        {"authorize": True, "authorize_learning": True, "variant": "relative-v1"},
    ):
        with pytest.raises(ValueError, match="authorization|registered offline pointer game"):
            run(profile, GAME, **args)
    with pytest.raises(ValueError, match="registered offline pointer game"):
        evaluate(profile, GAME, authorize=True, variant="mixed-v2", workflow="dashboard")

    class Lookalike(RelocatedMenuPuzzle):
        def observe(self):
            pytest.fail("unapproved fixture must be rejected before capture")

        def act(self, _action):
            pytest.fail("unapproved fixture must be rejected before action")

    for fixture, variant in ((Lookalike, "mixed-v2"), (RelocatedMenuPuzzle, "relative-v1")):
        with pytest.raises(ValueError, match="offline reward learning scope"):
            run_hybrid(
                fixture(), (), _never_reason, max_actions=1, max_requests=0, seconds=1,
                expected_capabilities=CAPS, recording=Recording(profile.root),
                reward_policy=RegionLearner(CAPS, variant=variant),
            )
