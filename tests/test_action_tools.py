import json
import os
from contextlib import closing
from unittest.mock import Mock

import pytest

from cvplay.action_tools import (ACTION_CONTRACT, ACTION_POLICY, KEY_CONTRACT, ActionFixture,
                                 ActionSandbox, ApprovedActionTool, parse_action, parse_scope, scope_dict)
from cvplay.actions import ActionCapabilities, action_dict
from cvplay.demo import DemoGame
from cvplay.engine import run_episode, EVALUATION_SEEDS
from cvplay.models import OpenAIModel
from cvplay.storage import Profile
from cvplay.targets import TargetPuzzle
from cvplay.tools import Fixture, ToolRegistry, ApprovedTool
from cvplay.tool_workflow import benchmark_tool, refine_tool

IMAGE = "sha256:" + "a" * 64
CAPS = TargetPuzzle.action_capabilities
ACTIONS = [{"kind": "click", "point": [.2, .2], "button": "left"},
           {"kind": "hold", "keys": ["space"], "duration_ms": 250},
           {"kind": "drag", "point": [.2, .5], "end": [.8, .5], "button": "left", "duration_ms": 300}]
SOURCE = """def decide(frame, capabilities):
    import base64
    rgb = base64.b64decode(frame['rgb'])
    return {"%s": %s, "%s": %s, "%s": %s}.get(str(tuple(rgb[-3:])))
""" % (TargetPuzzle.colors[0], repr(ACTIONS[0]), TargetPuzzle.colors[1], repr(ACTIONS[1]), TargetPuzzle.colors[2], repr(ACTIONS[2]))


def cases():
    game = TargetPuzzle()
    result = []
    for i, raw in enumerate(ACTIONS):
        game.reset(i)
        result.append(ActionFixture(game.observe(), parse_action(raw, CAPS)))
    return result


def setup(tmp_path):
    registry = ToolRegistry(Profile(tmp_path))
    ident = registry.stage("targets", SOURCE, contract=ACTION_CONTRACT)
    sandbox = Mock(image=IMAGE)
    sandbox.propose_action.side_effect = lambda source, frame, caps: parse_action(ACTIONS[TargetPuzzle.colors.index(frame.pixel(.5,.5))], caps)
    return registry, ident, sandbox


def test_action_tool_lifecycle_and_benchmark(tmp_path):
    registry, ident, sandbox = setup(tmp_path)
    assert ident != registry.stage("targets", SOURCE)
    assert registry.contract(ident) == ACTION_CONTRACT
    with pytest.raises(ValueError, match="scope"):
        registry.approved_source(ident, IMAGE)
    report = registry.validate(ident, cases(), sandbox, capabilities=CAPS)
    assert report["passed"] and report["scope"] == scope_dict(CAPS) and report["runtime_policy"] == ACTION_POLICY
    registry.approve(ident, report["id"])
    registry = ToolRegistry(Profile(tmp_path))
    tool = ApprovedActionTool(registry, ident, sandbox, CAPS)
    result = run_episode(TargetPuzzle(), registry.profile, None, "goal", tool=tool)
    assert result.terminal and result.reward == 3 and result.tool_calls == 3 and result.model_calls == 0
    events = [json.loads(l) for l in (registry.profile.root / "sessions" / result.session / "events.jsonl").read_text().splitlines()]
    assert [e["action"] for e in events if e["event"] == "action_request"] == ACTIONS
    assert next(e for e in events if e["event"] == "configuration")["tool"]["scope"] == scope_dict(CAPS)
    report = benchmark_tool(registry, sandbox, ident, "targets", TargetPuzzle, "goal", capabilities=CAPS)
    assert report["summary"]["meets_reference_gate"]
    assert report["summary"]["candidate"]["terminal"] == len(EVALUATION_SEEDS)
    assert registry.profile.champion() == (None, [])


def test_scope_and_revocation_fail_closed(tmp_path):
    registry, ident, sandbox = setup(tmp_path)
    report = registry.validate(ident, cases(), sandbox, capabilities=CAPS)
    registry.approve(ident, report["id"])
    wider = ActionCapabilities(CAPS.keys, CAPS.extended + ("move",), CAPS.buttons)
    for caps in (wider, ActionCapabilities(CAPS.keys, ("click",), CAPS.buttons)):
        with pytest.raises(ValueError, match="scope"):
            ApprovedActionTool(registry, ident, sandbox, caps)
    tool = ApprovedActionTool(registry, ident, sandbox, CAPS)
    sandbox.propose_action.reset_mock()
    with pytest.raises(ValueError, match="scope"):
        tool.propose_action(cases()[0].frame, wider)
    sandbox.propose_action.assert_not_called()
    def reapprove(*args):
        registry.revoke(ident)
        registry.approve(ident, report["id"])
        return cases()[0].expected
    sandbox.propose_action.side_effect = reapprove
    with pytest.raises(ValueError, match="approval changed"):
        tool.propose_action(cases()[0].frame, CAPS)
    with pytest.raises(ValueError, match="scope"):
        ApprovedTool(registry, ident, sandbox)
    with pytest.raises(ValueError, match="key-v1"):
        refine_tool(registry, sandbox, Mock(), ident, "name", [], [], "goal")


def test_legacy_approval_survives_contract_migration(tmp_path):
    registry = ToolRegistry(Profile(tmp_path))
    game = DemoGame()
    cases = []
    from cvplay.core import Action
    for i, key in enumerate(("s", "d", "a")):
        game.reset(i)
        cases.append(Fixture(game.observe(), game.allowed_keys, key))
    ident = registry.stage("old", "def decide(frame, keys): return None")
    sandbox = Mock(image=IMAGE)
    sandbox.propose.side_effect = [Action(f.expected) for f in cases]
    report = registry.validate(ident, cases, sandbox)
    registry.approve(ident, report["id"])
    approval = registry.approval(ident, IMAGE)
    with closing(registry.connect()) as db, db:
        db.execute("ALTER TABLE tools DROP COLUMN contract")
    registry = ToolRegistry(Profile(tmp_path))
    assert registry.contract(ident) == KEY_CONTRACT and registry.approval(ident, IMAGE) == approval


def test_invalid_fixtures_and_runtime_proposals(tmp_path):
    registry, ident, sandbox = setup(tmp_path)
    with pytest.raises(ValueError, match="scope"):
        registry.validate(ident, cases(), sandbox)
    with pytest.raises(ValueError, match="Duplicate"):
        registry.validate(ident, [cases()[0], cases()[0]], sandbox, capabilities=CAPS)
    sandbox.propose_action.side_effect = None
    from cvplay.actions import ExtendedAction
    sandbox.propose_action.return_value = ExtendedAction.parse({"kind": "move", "point": [.5, .5]})
    report = registry.validate(ident, cases(), sandbox, capabilities=CAPS)
    assert not report["passed"]
    with pytest.raises(ValueError, match="latest"):
        registry.approve(ident, report["id"])


def test_action_sandbox_payload_and_strict_result(monkeypatch):
    sandbox = ActionSandbox.__new__(ActionSandbox)
    sandbox.image = IMAGE
    execute = Mock(return_value=json.dumps({"action": ACTIONS[0]}).encode())
    monkeypatch.setattr(sandbox, "_execute", execute)
    assert action_dict(sandbox.propose_action(SOURCE, cases()[0].frame, CAPS)) == ACTIONS[0]
    assert json.loads(execute.call_args.args[0])["capabilities"] == CAPS.describe()
    from cvplay.sandbox import CandidateError
    for raw in ({"key": "space"}, {"action": {"kind": "click", "point": [0,0], "button": "right"}}):
        execute.return_value = json.dumps(raw).encode()
        with pytest.raises(CandidateError, match="invalid_proposal"):
            sandbox.propose_action(SOURCE, cases()[0].frame, CAPS)
    with pytest.raises(ValueError, match="key-v1"):
        sandbox.propose(SOURCE, cases()[0].frame, CAPS.keys)
    assert "capabilities" in sandbox.create_args("test")[-1]


def test_generation_and_scope_parser(monkeypatch):
    model = OpenAIModel("http://localhost:8080/v1", "test")
    chat = Mock(return_value={"source": SOURCE})
    monkeypatch.setattr(model, "_chat", chat)
    assert model.generate_action_tool(cases()[0].frame, CAPS, [], "goal") == SOURCE
    assert chat.call_args.args[1]["capabilities"] == CAPS.describe()
    assert parse_scope(scope_dict(CAPS)) == CAPS
    with pytest.raises(ValueError):
        parse_scope(scope_dict(CAPS) | {"buttons": ["other"]})


@pytest.mark.skipif(not os.environ.get("CVPLAY_TEST_IMAGE"), reason="Docker integration requires explicit test image")
def test_real_docker_extended_actions(tmp_path):
    registry, ident, _ = setup(tmp_path)
    sandbox = ActionSandbox(os.environ["CVPLAY_TEST_IMAGE"])
    report = registry.validate(ident, cases(), sandbox, capabilities=CAPS)
    assert report["passed"], report
    registry.approve(ident, report["id"])
    result = run_episode(TargetPuzzle(), registry.profile, None, "goal",
                         tool=ApprovedActionTool(registry, ident, sandbox, CAPS), max_age=120)
    assert result.reward == 3 and result.terminal and result.tool_calls == 3 and result.model_calls == 0


def test_action_cli_lifecycle(tmp_path, monkeypatch, capsys):
    from cvplay.cli import main
    import cvplay.action_tools as action_tools

    registry, _, sandbox = setup(tmp_path / "profile")
    monkeypatch.setattr(action_tools, "ActionSandbox", lambda image: sandbox)
    scope = tmp_path / "scope.json"
    scope.write_text(json.dumps(scope_dict(CAPS)), encoding="utf-8")
    source = tmp_path / "tool.py"
    source.write_text(SOURCE, encoding="utf-8")
    entries = []
    for i, fixture in enumerate(cases()):
        frame = tmp_path / f"frame{i}.png"
        frame.write_bytes(fixture.frame.png)
        entries.append(dict(frame=frame.name, expected=action_dict(fixture.expected)))
    manifest = tmp_path / "fixtures.json"
    manifest.write_text(json.dumps(entries), encoding="utf-8")
    prefix = ["--profile", str(registry.profile.root)]
    main(prefix + ["tool-stage", "cli", str(source), "--contract", ACTION_CONTRACT])
    ident = capsys.readouterr().out.strip()
    main(prefix + ["tool-validate", ident, str(manifest), "--capabilities", str(scope), "--image", IMAGE])
    report = json.loads(capsys.readouterr().out)
    main(prefix + ["tool-approve", ident, report["id"], "--confirm"])
    main(prefix + ["tool-run", ident, str(tmp_path / "frame0.png"), "--capabilities", str(scope), "--image", IMAGE])
    assert json.loads(capsys.readouterr().out) == {"action": ACTIONS[0]}
    main(prefix + ["tool-play-demo", ident, "--game", "targets", "--image", IMAGE])
    assert json.loads(capsys.readouterr().out)["reward"] == 3
    main(prefix + ["tool-benchmark", ident, "--game", "targets", "--image", IMAGE])
    assert json.loads(capsys.readouterr().out)["summary"]["meets_reference_gate"]
    with pytest.raises(SystemExit):
        main(prefix + ["tool-validate", ident, str(manifest), "--image", IMAGE])


def test_trusted_reference_runner_protocol():
    # Only the constant repository-owned test source runs here, not a generated tool.
    import subprocess
    import sys
    from cvplay.action_tools import ACTION_RUNNER
    from cvplay.sandbox import frame_data

    for fixture in cases():
        request = dict(source=SOURCE, frame=frame_data(fixture.frame), capabilities=CAPS.describe())
        proc = subprocess.run([sys.executable, "-I", "-S", "-c", ACTION_RUNNER],
                              input=json.dumps(request), text=True, capture_output=True, timeout=5, check=True)
        assert json.loads(proc.stdout) == {"action": action_dict(fixture.expected)}
        assert not proc.stderr


def test_scope_coverage_required_before_validation(tmp_path):
    registry, ident, sandbox = setup(tmp_path)
    with pytest.raises(ValueError, match="coverage"):
        registry.validate(ident, cases()[:2], sandbox, capabilities=CAPS)
    wider = ActionCapabilities(CAPS.keys, CAPS.extended, ("left", "right"))
    with pytest.raises(ValueError, match="coverage"):
        registry.validate(ident, cases(), sandbox, capabilities=wider)
    sandbox.propose_action.assert_not_called()
    assert registry.reports(ident) == []


def test_legacy_partial_action_approval_invalidated_without_losing_history(tmp_path):
    registry, ident, sandbox = setup(tmp_path)
    report = registry.validate(ident, cases(), sandbox, capabilities=CAPS)
    registry.approve(ident, report["id"])
    old = registry.approval(ident, IMAGE, CAPS)
    assert ToolRegistry(Profile(tmp_path)).approval(ident, IMAGE, CAPS) == old
    # Simulate a successful report issued before scope-coverage checks existed.
    with closing(registry.connect()) as db, db:
        row = json.loads(db.execute("SELECT report FROM validations WHERE id=?", (report["id"],)).fetchone()[0])
        row["fixtures"] = row["fixtures"][:2]
        row["results"] = row["results"][:2]
        db.execute("UPDATE validations SET report=? WHERE id=?", (json.dumps(row), report["id"]))
    with pytest.raises(ValueError, match="coverage"):
        registry.approval(ident, IMAGE, CAPS)
    with pytest.raises(ValueError, match="coverage"):
        registry.approve(ident, report["id"])
    migrated = ToolRegistry(Profile(tmp_path))
    assert migrated.list()[0]["approved_validation"] is None
    assert migrated.get(ident) == SOURCE
    assert migrated.reports(ident)[0]["passed"]


def test_benchmark_rejects_mismatched_baseline_scope(tmp_path):
    from cvplay.tool_workflow import WorkflowStore
    registry, ident, sandbox = setup(tmp_path)
    report = registry.validate(ident, cases(), sandbox, capabilities=CAPS)
    registry.approve(ident, report["id"])
    sandbox.propose_action.reset_mock()

    class WrongScope(TargetPuzzle):
        action_capabilities = ActionCapabilities(CAPS.keys, ("hold",), ())
        closed = False

        def close(self):
            self.closed = True

    env = WrongScope()
    with pytest.raises(ValueError, match="Benchmark environment action scope"):
        benchmark_tool(registry, sandbox, ident, "targets", lambda: env, "goal", capabilities=CAPS)
    sandbox.propose_action.assert_not_called()
    assert env.closed
    assert WorkflowStore(registry).list()[0]["state"] == "failed"


def test_approval_rechecked_after_final_capability_read(tmp_path):
    registry, ident, sandbox = setup(tmp_path)
    report = registry.validate(ident, cases(), sandbox, capabilities=CAPS)
    registry.approve(ident, report["id"])

    class RevokingGame(TargetPuzzle):
        reads = 0

        @property
        def action_capabilities(self):
            self.reads += 1
            if self.reads == 2:
                registry.revoke(ident)
            return CAPS

        def act(self, action):
            pytest.fail("must not dispatch revoked tool proposal")

    with pytest.raises(ValueError, match="not approved"):
        run_episode(RevokingGame(), registry.profile, None, "goal",
                    tool=ApprovedActionTool(registry, ident, sandbox, CAPS))


def refinement_cases(mark):
    from io import BytesIO
    from PIL import Image
    from cvplay.core import Observation

    result = []
    for fixture in cases():
        with Image.open(BytesIO(fixture.frame.png)) as im:
            im.putpixel((0, 0), (mark, mark, mark))
            result.append(ActionFixture(Observation.from_image(im), fixture.expected))
    return result


def refinement_setup(tmp_path):
    registry, _, sandbox = setup(tmp_path)
    broken = "def decide(frame, capabilities): return None"
    ident = registry.stage("broken", broken, contract=ACTION_CONTRACT)
    original = sandbox.propose_action.side_effect
    sandbox.propose_action.side_effect = lambda source, frame, caps: (None if source == broken else original(source, frame, caps))
    model = Mock(repair_action_tool=Mock(return_value=SOURCE))
    return registry, ident, sandbox, model


def test_action_refinement_and_explicit_approval(tmp_path):
    registry, ident, sandbox, model = refinement_setup(tmp_path)
    dev, held = refinement_cases(1), refinement_cases(2)
    run = refine_tool(registry, sandbox, model, ident, "repaired", dev, held, "goal", capabilities=CAPS)
    assert run["state"] == "complete" and run["summary"]["repairs"] == 1
    candidate = run["summary"]["candidate"]
    assert registry.contract(candidate) == ACTION_CONTRACT
    assert registry.get(candidate) == SOURCE and not registry.reports(ident)
    assert run["parameters"]["scope"] == scope_dict(CAPS)
    assert run["parameters"]["runtime_policy"] == ACTION_POLICY
    frame, scope, source, feedback, goal = model.repair_action_tool.call_args.args
    assert frame == dev[0].frame and scope == CAPS and source == registry.get(ident)
    assert feedback == {"example": 0, "cases": [{"expected": raw, "actual": None, "passed": False} for raw in ACTIONS]}
    model.repair_tool.assert_not_called()
    with pytest.raises(ValueError, match="not approved"):
        ApprovedActionTool(registry, candidate, sandbox, CAPS)
    registry.approve(candidate, run["summary"]["validation"])
    result = benchmark_tool(registry, sandbox, candidate, "targets", TargetPuzzle, "goal", capabilities=CAPS)
    assert result["summary"]["meets_reference_gate"]
    assert result["summary"]["candidate"]["score"] == 3


def test_action_refinement_preflight(tmp_path):
    registry, ident, sandbox, model = refinement_setup(tmp_path)
    dev, held = refinement_cases(1), refinement_cases(2)
    with pytest.raises(ValueError, match="scope"):
        refine_tool(registry, sandbox, model, ident, "repaired", dev, held, "goal")
    with pytest.raises(ValueError, match="overlap"):
        refine_tool(registry, sandbox, model, ident, "repaired", dev, dev, "goal", capabilities=CAPS)
    with pytest.raises(ValueError, match="coverage"):
        refine_tool(registry, sandbox, model, ident, "repaired", dev[:2], held, "goal", capabilities=CAPS)
    sandbox.propose_action.assert_not_called()
    model.repair_action_tool.assert_not_called()


def test_action_refinement_holdout_failure_and_existing_approval(tmp_path):
    registry, ident, sandbox, model = refinement_setup(tmp_path)
    dev, held = refinement_cases(1), refinement_cases(2)
    original = sandbox.propose_action.side_effect
    sandbox.propose_action.side_effect = lambda s, f, c: (None if f.digest in {x.frame.digest for x in held} else original(s, f, c))
    run = refine_tool(registry, sandbox, model, ident, "repaired", dev, held, "goal", capabilities=CAPS)
    assert run["summary"]["reason"] == "holdout_failed" and model.repair_action_tool.call_count == 1
    with pytest.raises(ValueError, match="latest"):
        registry.approve(run["summary"]["candidate"], run["summary"]["validation"])
    sandbox.propose_action.side_effect = original
    candidate = registry.stage("repaired", SOURCE, contract=ACTION_CONTRACT)
    report = registry.validate(candidate, held, sandbox, capabilities=CAPS)
    registry.approve(candidate, report["id"])
    approval = registry.approval(candidate, IMAGE, CAPS)
    with pytest.raises(ValueError, match="existing approval"):
        refine_tool(registry, sandbox, model, ident, "repaired", dev, held, "goal", capabilities=CAPS)
    assert registry.approval(candidate, IMAGE, CAPS) == approval


@pytest.mark.parametrize("reason", ["repeated_source", "repair_budget", "execution_error", "candidate_error"])
def test_action_refinement_bounded_errors(tmp_path, reason):
    from cvplay.sandbox import CandidateError

    registry, ident, sandbox, model = refinement_setup(tmp_path)
    original = sandbox.propose_action.side_effect
    if reason == "repeated_source":
        model.repair_action_tool.return_value = registry.get(ident)
    elif reason == "repair_budget":
        sandbox.propose_action.side_effect = lambda *a: None
    elif reason == "execution_error":
        sandbox.propose_action.side_effect = RuntimeError("uncertain cleanup")
    else:
        def propose(source, frame, caps):
            if source == registry.get(ident):
                raise CandidateError("syntax")
            return original(source, frame, caps)
        sandbox.propose_action.side_effect = propose
    run = refine_tool(registry, sandbox, model, ident, "repaired", refinement_cases(1), refinement_cases(2),
                      "goal", capabilities=CAPS, max_repairs=1)
    assert run["summary"]["reason"] == ("holdout_passed" if reason == "candidate_error" else reason)
    assert model.repair_action_tool.call_count == (0 if reason == "execution_error" else 1)
    if reason == "candidate_error":
        assert model.repair_action_tool.call_args.args[3]["cases"][0]["candidate_error"] == "syntax"
    else:
        assert not any(e.get("stage") == "holdout_started" for e in run["events"])


def test_action_repair_model_response(monkeypatch):
    model = OpenAIModel("http://localhost:8080/v1", "test")
    chat = Mock(return_value={"source": SOURCE})
    monkeypatch.setattr(model, "_chat", chat)
    feedback = {"example": 0, "cases": [{"expected": ACTIONS[0], "actual": None, "passed": False}]}
    frame = cases()[0].frame
    assert model.repair_action_tool(frame, CAPS, SOURCE, feedback, "goal") == SOURCE
    assert chat.call_args.args[1] == {"goal": "goal", "capabilities": CAPS.describe(), "source": SOURCE,
                                      "development_feedback": feedback}
    chat.return_value = {"source": SOURCE, "scope": {}}
    with pytest.raises(ValueError, match="Invalid repaired action tool"):
        model.repair_action_tool(frame, CAPS, SOURCE, feedback, "goal")


@pytest.mark.parametrize("saved_model", [False, True])
def test_action_refinement_cli(tmp_path, monkeypatch, capsys, saved_model):
    import cvplay.cli as cli
    import cvplay.action_tools as action_tools
    import cvplay.model_config as model_config

    registry, ident, sandbox, model = refinement_setup(tmp_path / "profile")
    monkeypatch.setattr(action_tools, "ActionSandbox", lambda image: sandbox)
    constructor = Mock(return_value=model)
    monkeypatch.setattr(model_config, "OpenAIModel", constructor)
    monkeypatch.delenv("CV_PLAY_API_KEY", raising=False)
    if saved_model:
        registry.profile.set_setting("model_config", dict(
            endpoint="http://localhost:8080/v1", model="test", key_env="CV_PLAY_API_KEY",
            timeout=42, deadline=90, retries=1, structured_json=True))
    scope = tmp_path / "scope.json"
    scope.write_text(json.dumps(scope_dict(CAPS)), encoding="utf-8")
    manifests = []
    for mark in (1, 2):
        entries = []
        for i, fixture in enumerate(refinement_cases(mark)):
            frame = tmp_path / f"frame{mark}-{i}.png"
            frame.write_bytes(fixture.frame.png)
            entries.append(dict(frame=frame.name, expected=action_dict(fixture.expected)))
        manifest = tmp_path / f"cases{mark}.json"
        manifest.write_text(json.dumps(entries), encoding="utf-8")
        manifests.append(str(manifest))
    args = ["--profile", str(registry.profile.root), "tool-refine", ident, "repaired", *manifests,
            "--image", IMAGE, "--goal", "goal", "--authorize"]
    if not saved_model:
        args += ["--endpoint", "http://localhost:8080/v1", "--model", "test"]
    with pytest.raises(SystemExit):
        cli.main(args)
    constructor.assert_not_called()
    cli.main(args + ["--capabilities", str(scope)])
    assert json.loads(capsys.readouterr().out)["state"] == "complete"
    assert constructor.call_args.args[:2] == ("http://localhost:8080/v1", "test")
    assert constructor.call_args.kwargs["max_calls"] == 18
    assert constructor.call_args.kwargs["retries"] == (1 if saved_model else 2)


@pytest.mark.skipif(not os.environ.get("CVPLAY_TEST_IMAGE"), reason="Docker integration requires explicit test image")
def test_real_docker_action_refinement(tmp_path):
    registry = ToolRegistry(Profile(tmp_path))
    ident = registry.stage("broken", "def decide(frame, capabilities): return (", contract=ACTION_CONTRACT)
    model = Mock(repair_action_tool=Mock(return_value=SOURCE))
    sandbox = ActionSandbox(os.environ["CVPLAY_TEST_IMAGE"])
    run = refine_tool(registry, sandbox, model, ident, "repaired", refinement_cases(1), refinement_cases(2),
                      "goal", capabilities=CAPS)
    assert run["state"] == "complete", run
    assert model.repair_action_tool.call_args.args[3]["cases"][0]["candidate_error"] == "syntax"
    candidate = run["summary"]["candidate"]
    registry.approve(candidate, run["summary"]["validation"])
    result = run_episode(TargetPuzzle(), registry.profile, None, "goal", max_age=120,
                         tool=ApprovedActionTool(registry, candidate, sandbox, CAPS))
    assert result.reward == 3 and result.terminal and result.model_calls == 0


@pytest.mark.parametrize("fail", [False, True])
def test_action_refinement_audits_physical_http_attempts(tmp_path, monkeypatch, fail):
    from io import BytesIO
    from urllib.error import HTTPError
    from cvplay.models import ModelRequestError
    from cvplay.tool_workflow import WorkflowStore

    registry, ident, sandbox, _ = refinement_setup(tmp_path)
    model = OpenAIModel("http://localhost:8080/v1", "test", max_calls=3, retries=2)
    monkeypatch.setattr("cvplay.models.time.sleep", lambda _: None)
    response = BytesIO(json.dumps({"choices": [{"message": {
        "content": json.dumps({"source": SOURCE})}}]}).encode())
    responses = [HTTPError(model.url, 429, "", {}, BytesIO()),
                 HTTPError(model.url, 401, "", {}, BytesIO()) if fail else response]
    requests = []

    def open_request(req, **kwargs):
        requests.append(json.loads(req.data))
        value = responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(model.opener, "open", open_request)
    dev, held = refinement_cases(1), refinement_cases(2)

    def run():
        return refine_tool(registry, sandbox, model, ident, "repaired", dev, held, "goal",
                           capabilities=CAPS, max_repairs=1)

    if fail:
        with pytest.raises(ModelRequestError, match="HTTP 401"):
            run()
        store = WorkflowStore(registry)
        report = store.get(store.list()[0]["id"])
        assert report["state"] == "failed"
        assert not any(e.get("stage") == "holdout_started" for e in report["events"])
    else:
        report = run()
        assert report["state"] == "complete" and report["summary"]["repairs"] == 1
    assert model.calls == 2 and model.decisions == 1
    assert [e for e in report["events"] if e.get("stage") == "model_request"] == [
        {"stage": "model_request", "attempt": 1, "http_requests": 2}]
    assert len(requests) == 2 and requests[0] == requests[1]
    import base64
    image_url = requests[0]["messages"][1]["content"][1]["image_url"]["url"]
    assert base64.b64decode(image_url.split(",", 1)[1]) == dev[0].frame.png
    assert not any(f.frame.digest in json.dumps(requests) for f in held)
    assert all(t["approved_validation"] is None for t in registry.list())


def test_action_benchmark_uses_persistent_seed_configuration(tmp_path):
    registry, ident, sandbox = setup(tmp_path)
    report = registry.validate(ident, cases(), sandbox, capabilities=CAPS)
    registry.approve(ident, report["id"])
    seeds = (50, 51, 52)
    registry.profile.evaluation_seeds(EVALUATION_SEEDS, seeds)
    run = benchmark_tool(registry, sandbox, ident, "targets", TargetPuzzle, "goal",
                         capabilities=CAPS)
    assert run["parameters"]["seeds"] == list(seeds)
    assert [pair["seed"] for pair in run["summary"]["pairs"]] == list(seeds)
    assert run["summary"]["candidate"]["terminal"] == len(seeds)
    assert all(event["http_requests"] == 0 for event in run["events"])
