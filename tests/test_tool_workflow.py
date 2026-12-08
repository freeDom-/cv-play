import json
import os
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from cvplay.core import Action, Observation, Outcome
from cvplay.demo import DemoGame
from cvplay.engine import EVALUATION_SEEDS
from cvplay.models import OpenAIModel
from cvplay.storage import Profile
from cvplay.tools import Fixture, ToolRegistry
from cvplay.tool_workflow import WorkflowStore, benchmark_tool, refine_tool

IMAGE = "sha256:" + "a" * 64
OLD = "def decide(frame, keys): return 's'"
NEW = """def decide(frame, keys):
    import base64
    rgb = base64.b64decode(frame['rgb'])
    w, h = frame['width'], frame['height']
    pos = (h // 2 * w + w // 2) * 3
    return {(220,40,40): 's', (40,180,60): 'd', (40,80,220): 'a'}.get(tuple(rgb[pos:pos+3]))
"""


def cases(mark):
    result = []
    for seed, expected in ((0, "s"), (1, "d"), (2, "a")):
        env = DemoGame(); env.reset(seed)
        from io import BytesIO
        with Image.open(BytesIO(env.observe().png)) as im:
            ImageDraw.Draw(im).point((0, 0), fill=(mark, mark, mark))
            result.append(Fixture(Observation.from_image(im), env.allowed_keys, expected))
    return result


def runtime():
    sandbox = Mock(image=IMAGE)
    def propose(source, frame, keys):
        if source == OLD:
            return Action("s")
        return Action({(220,40,40): "s", (40,180,60): "d", (40,80,220): "a"}[frame.pixel(.5,.5)])
    sandbox.propose.side_effect = propose
    return sandbox


def setup(tmp_path):
    registry = ToolRegistry(Profile(tmp_path))
    ident = registry.stage("policy", OLD)
    return registry, ident, runtime(), Mock(repair_tool=Mock(return_value=NEW))


def test_refine_then_independent_validation_and_benchmark(tmp_path):
    registry, ident, sandbox, model = setup(tmp_path)
    dev, holdout = cases(1), cases(2)
    run = refine_tool(registry, sandbox, model, ident, "policy", dev, holdout, "goal")
    assert run["state"] == "complete" and run["summary"]["repairs"] == 1
    candidate = run["summary"]["candidate"]
    assert candidate != ident and registry.get(ident) == OLD
    assert registry.get(candidate) == NEW
    args = model.repair_tool.call_args.args
    assert args[0] == dev[1].frame and args[3]["cases"][1]["expected"] == "d"
    assert not any(f.frame.digest in json.dumps(args[3]) for f in holdout)
    assert len(registry.reports(candidate)) == 1 and not registry.reports(ident)
    assert all(t["approved_validation"] is None for t in registry.list())
    registry = ToolRegistry(Profile(tmp_path))
    assert WorkflowStore(registry).get(run["id"]) == run
    registry.approve(candidate, run["summary"]["validation"])
    report = benchmark_tool(registry, sandbox, candidate, "stages", DemoGame, "goal")
    assert report["summary"]["baseline"]["score"] == 0
    assert report["summary"]["candidate"]["score"] == 3
    assert report["summary"]["candidate"]["terminal"] == len(EVALUATION_SEEDS)
    assert report["summary"]["improves_baseline"] and report["summary"]["all_terminal"]
    assert len(report["events"]) == 2*len(EVALUATION_SEEDS)
    assert not registry.profile.history() and registry.profile.champion() == (None, [])


def test_holdout_failure_is_not_repaired(tmp_path):
    registry, ident, sandbox, model = setup(tmp_path)
    dev, holdout = cases(1), cases(2)
    original = sandbox.propose.side_effect
    def propose(source, frame, keys):
        if frame.digest in {f.frame.digest for f in holdout}:
            return Action("s")
        return original(source, frame, keys)
    sandbox.propose.side_effect = propose
    run = refine_tool(registry, sandbox, model, ident, "policy", dev, holdout, "goal")
    assert run["state"] == "failed" and run["summary"]["reason"] == "holdout_failed"
    assert model.repair_tool.call_count == 1
    with pytest.raises(ValueError, match="latest"):
        registry.approve(run["summary"]["candidate"], run["summary"]["validation"])


def test_overlap_rejected_before_execution(tmp_path):
    registry, ident, sandbox, model = setup(tmp_path)
    with pytest.raises(ValueError, match="overlap"):
        refine_tool(registry, sandbox, model, ident, "policy", cases(1), cases(1), "goal")
    sandbox.propose.assert_not_called(); model.repair_tool.assert_not_called()
    assert WorkflowStore(registry).list() == []


@pytest.mark.parametrize("reason", ["repeated_source", "repair_budget", "execution_error"])
def test_bounded_failure(tmp_path, reason):
    registry, ident, sandbox, model = setup(tmp_path)
    if reason == "repeated_source":
        model.repair_tool.return_value = OLD
    elif reason == "repair_budget":
        sandbox.propose.side_effect = None
        sandbox.propose.return_value = Action("s")
    else:
        sandbox.propose.side_effect = RuntimeError("uncertain cleanup")
    run = refine_tool(registry, sandbox, model, ident, "policy", cases(1), cases(2), "goal", max_repairs=1)
    assert run["state"] == "failed" and run["summary"]["reason"] == reason
    assert model.repair_tool.call_count == (0 if reason == "execution_error" else 1)
    assert all(e.get("stage") != "holdout_started" for e in run["events"])


def test_existing_approval_preserved(tmp_path):
    registry, _, sandbox, model = setup(tmp_path)
    ident = registry.stage("policy", NEW)
    report = registry.validate(ident, cases(3), sandbox)
    registry.approve(ident, report["id"])
    old = registry.approval(ident, IMAGE)
    with pytest.raises(ValueError, match="existing approval"):
        refine_tool(registry, sandbox, model, ident, "policy", cases(1), cases(2), "goal")
    assert registry.approval(ident, IMAGE) == old
    assert WorkflowStore(registry).list()[0]["state"] == "failed"


def test_benchmark_unknown_reward_and_recovery_record(tmp_path):
    registry, _, sandbox, _ = setup(tmp_path)
    ident = registry.stage("policy", NEW)
    report = registry.validate(ident, cases(1), sandbox)
    registry.approve(ident, report["id"])
    class Unknown(DemoGame):
        def act(self, action):
            super().act(action)
            return Outcome()
    with pytest.raises(ValueError, match="native rewards"):
        benchmark_tool(registry, sandbox, ident, "stages", Unknown, "goal")
    store = WorkflowStore(registry)
    run = store.get(store.list()[0]["id"])
    assert run["state"] == "failed" and run["events"][-1]["unknown_rewards"] > 0


def test_model_repair_response_validation(monkeypatch):
    model = OpenAIModel("http://localhost:8080/v1", "test")
    chat = Mock(return_value={"source": NEW})
    monkeypatch.setattr(model, "_chat", chat)
    assert model.repair_tool(cases(1)[0].frame, ("s",), OLD, {"example": 0}, "goal") == NEW
    assert chat.call_args.args[1]["source"] == OLD
    chat.return_value = {"source": NEW, "unexpected": True}
    with pytest.raises(ValueError, match="Invalid repaired"):
        model.repair_tool(cases(1)[0].frame, ("s",), OLD, {}, "goal")


@pytest.mark.skipif(not os.environ.get("CVPLAY_TEST_IMAGE"), reason="Docker integration requires explicit test image")
def test_real_docker_refinement_and_benchmark(tmp_path):
    from cvplay.sandbox import DockerSandbox
    registry, ident, _, model = setup(tmp_path)
    sandbox = DockerSandbox(os.environ["CVPLAY_TEST_IMAGE"])
    # Exercise safe repair of an actual syntax failure, not only a wrong key.
    ident = registry.stage("broken", "def decide(frame, keys): return (")
    run = refine_tool(registry, sandbox, model, ident, "policy", cases(1), cases(2), "goal")
    assert model.repair_tool.call_args.args[3]["cases"][0]["candidate_error"] == "syntax"
    assert run["state"] == "complete", run
    candidate = run["summary"]["candidate"]
    registry.approve(candidate, run["summary"]["validation"])
    report = benchmark_tool(registry, sandbox, candidate, "stages", DemoGame, "goal")
    assert report["summary"]["candidate"]["score"] == 3
    assert report["summary"]["all_terminal"] and report["summary"]["improves_baseline"]


def test_classified_candidate_error_can_be_repaired(tmp_path):
    from cvplay.sandbox import CandidateError

    registry, ident, sandbox, model = setup(tmp_path)
    original = sandbox.propose.side_effect

    def propose(source, frame, keys):
        if source == OLD:
            raise CandidateError("syntax")
        return original(source, frame, keys)

    sandbox.propose.side_effect = propose
    run = refine_tool(registry, sandbox, model, ident, "policy", cases(1), cases(2), "goal")
    assert run["state"] == "complete" and run["summary"]["repairs"] == 1
    feedback = model.repair_tool.call_args.args[3]
    assert feedback == {"example": 0, "cases": [{"expected": "s", "keys": cases(1)[0].keys,
                                                "passed": False, "candidate_error": "syntax"}]}
    assert registry.list()[-1]["approved_validation"] is None


def test_reference_gate_distinguishes_partial_score_and_balances_order(tmp_path):
    registry, _, sandbox, _ = setup(tmp_path)
    ident = registry.stage("policy", NEW)
    report = registry.validate(ident, cases(1), sandbox)
    registry.approve(ident, report["id"])
    run = benchmark_tool(registry, sandbox, ident, "stages", DemoGame, "goal", max_steps=1)
    summary = run["summary"]
    assert summary["improves_baseline"] and not summary["all_terminal"]
    assert not summary["meets_reference_gate"]
    assert len(summary["pairs"]) == len(EVALUATION_SEEDS)
    assert all(p["score_delta"] == 1 for p in summary["pairs"])
    assert [e["arm"] for e in run["events"]] == ["baseline", "candidate", "candidate", "baseline"] * 2
    complete = benchmark_tool(registry, sandbox, ident, "stages", DemoGame, "goal")
    assert complete["summary"]["meets_reference_gate"]


def test_finished_workflow_is_immutable(tmp_path):
    registry, _, _, _ = setup(tmp_path)
    store = WorkflowStore(registry)
    ident = store.start("test", {})
    with pytest.raises(ValueError, match="Invalid final"):
        store.finish(ident, "running", {})
    store.event(ident, {"stage": "test"})
    finished = store.finish(ident, "complete", {"result": 1})
    with pytest.raises(ValueError, match="not running"):
        store.finish(ident, "failed", {})
    with pytest.raises(ValueError, match="not running"):
        store.event(ident, {"stage": "late"})
    assert store.get(ident) == finished
