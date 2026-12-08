import json

import pytest

from cvplay.actions import ActionCapabilities, ExtendedAction
from cvplay.core import Action, Skill, Outcome
from cvplay.demo import DemoGame
from cvplay.engine import run_episode
from cvplay.moving import MovingPuzzle
from cvplay.plans import Plan, PlanRunner, PlanStep, benchmark_plan
from cvplay.relative import Anchor, RelativeSkill
from cvplay.storage import Profile


def moving_plan():
    click = RelativeSkill(Anchor((7, 6, 1)), ExtendedAction.parse(dict(kind="click", point=[0, 0], button="left")))
    drag = RelativeSkill(Anchor((1, 6, 7)),
                         ExtendedAction.parse(dict(kind="drag", point=[0, 0], end=[1, 1], button="left", duration_ms=250)),
                         Anchor((1, 7, 2)))
    return Plan("Two objectives", (PlanStep(click, "positive_reward"), PlanStep(drag, "positive_reward")))


def test_relative_plan_reobserves_each_step_and_benchmarks(tmp_path):
    profile = Profile(tmp_path)
    plan = moving_plan()
    assert Plan.parse(plan.to_dict()) == plan
    for seed in range(5):
        env = MovingPuzzle()
        env.reset(seed)
        result = run_episode(env, profile, None, "goal", plan=plan)
        assert result.terminal and result.reward == 2 and result.steps == result.plan_steps == 2
        assert result.plan_completed and result.model_calls == result.tool_calls == 0
    report = benchmark_plan(profile, "moving", MovingPuzzle, "goal", plan)
    assert report["meets_reference_gate"] and report["candidate_score"] == 2
    assert profile.champion() == (None, []) and not profile.history()


def test_plan_precondition_and_postcondition_fail_closed(tmp_path):
    profile = Profile(tmp_path)
    wrong = Skill(.5, .5, (1, 2, 3), 0, Action("s"))
    result = run_episode(DemoGame(), profile, None, "goal",
                         plan=Plan("Wrong", (PlanStep(wrong, "positive_reward"),)))
    assert result.steps == 0 and not result.plan_completed
    fail = Skill(.5, .5, DemoGame.colors[0], 0, Action("a"))
    result = run_episode(DemoGame(), profile, None, "goal",
                         plan=Plan("Fail", (PlanStep(fail, "positive_reward"), PlanStep(fail, "positive_reward"))))
    assert result.steps == 1 and not result.plan_completed and result.plan_steps == 0


def test_preflight_validates_entire_plan_scope(tmp_path):
    class Guarded(DemoGame):
        def observe(self):
            pytest.fail("Unauthorized plan must not reach observation")
    good = Skill(.5, .5, DemoGame.colors[0], 0, Action("s"))
    bad = Skill(.5, .5, DemoGame.colors[1], 0, Action("f12"))
    plan = Plan("Scope", (PlanStep(good, "positive_reward"), PlanStep(bad, "positive_reward")))
    with pytest.raises(ValueError, match="allowlist"):
        run_episode(Guarded(), Profile(tmp_path), None, "goal", plan=plan)


def test_plan_schema_limits_and_exclusive_execution(tmp_path):
    raw = moving_plan().to_dict()
    for changes in ({"schema_version": True}, {"steps": []}, {"steps": raw["steps"]*9},
                    {"steps": [dict(raw["steps"][0], expect="anything")]}):
        with pytest.raises(ValueError):
            Plan.parse(raw | changes)
    with pytest.raises(ValueError, match="exclusive"):
        run_episode(MovingPuzzle(), Profile(tmp_path), None, "goal", plan=moving_plan(), learn=True)


def test_plan_cli(tmp_path, capsys):
    from cvplay.cli import main
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(moving_plan().to_dict()))
    prefix = ["--profile", str(tmp_path / "profile")]
    main(prefix + ["plan-play-demo", str(path), "--game", "moving", "--seed", "99"])
    assert json.loads(capsys.readouterr().out)["plan_completed"]
    main(prefix + ["plan-benchmark", str(path), "--game", "moving"])
    assert json.loads(capsys.readouterr().out)["meets_reference_gate"]


def test_plan_cursor_requires_exact_pending_action_and_observation():
    from dataclasses import replace
    env = MovingPuzzle()
    obs = env.observe()
    runner = PlanRunner(moving_plan(), env.action_capabilities)
    with pytest.raises(RuntimeError, match="awaiting"):
        runner.advance(obs, None, obs, Outcome(1), "native")
    action = runner.propose(obs, env.action_capabilities)
    with pytest.raises(RuntimeError, match="awaiting"):
        runner.propose(obs, env.action_capabilities)
    with pytest.raises(RuntimeError, match="does not match"):
        runner.advance(replace(obs, geometry=(1, 2, 3, 4)), action, obs, Outcome(1), "native")
    outcome = env.act(action)
    runner.advance(obs, action, env.observe(), outcome, "native")
    assert runner.index == 1


def test_plan_file_rejects_duplicate_fields(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"schema_version":1,"schema_version":1,"name":"x","steps":[]}')
    with pytest.raises(ValueError, match="Duplicate"):
        Plan.load(path)
