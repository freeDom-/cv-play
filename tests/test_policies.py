from unittest.mock import Mock

import pytest

from cvplay.actions import ExtendedAction
from cvplay.core import Action, Skill
from cvplay.demo import DemoGame
from cvplay.moving import MovingPuzzle
from cvplay.plans import Plan, PlanStep
from cvplay.policies import PolicyStore
from cvplay.relative import Anchor, RelativeSkill
from cvplay.storage import Profile
from cvplay.tools import Fixture, ToolRegistry


IMAGE = "sha256:" + "a"*64


def approved_demo_tool(profile):
    registry = ToolRegistry(profile)
    ident = registry.stage("policy", "def decide(frame, keys): return None")
    sandbox = Mock(image=IMAGE)
    sandbox.propose.side_effect = lambda source, obs, keys: Action({
        DemoGame.colors[0]: "s", DemoGame.colors[1]: "d", DemoGame.colors[2]: "a"}[obs.pixel(.5, .5)])
    fixtures = []
    for seed, key in enumerate(("s", "d", "a")):
        env = DemoGame()
        env.reset(seed)
        fixtures.append(Fixture(env.observe(), env.allowed_keys, key))
    report = registry.validate(ident, fixtures, sandbox)
    registry.approve(ident, report["id"])
    return registry, ident, sandbox


def test_select_approved_tool_and_pin_approval(tmp_path):
    profile = Profile(tmp_path)
    registry, ident, sandbox = approved_demo_tool(profile)
    unapproved = registry.stage("unapproved", "def decide(frame, keys): return 'a'")
    store = PolicyStore(profile)
    result = store.select("stages", DemoGame, "goal", runtime=sandbox)
    assert result["promoted"] == 1
    assert result["selected"]["tool"]["id"] == ident
    assert all(c["policy"].get("tool", {}).get("id") != unapproved for c in result["candidates"])
    assert profile.champion() == (None, []) and not profile.history()
    restarted = PolicyStore(Profile(tmp_path))
    replay = restarted.play("stages", DemoGame, "goal", runtime=sandbox, seed=2)
    assert replay.terminal and replay.reward == 3 and replay.model_calls == 0
    assert restarted.select("stages", DemoGame, "goal", runtime=sandbox)["promoted"] is None
    registry.revoke(ident)
    with pytest.raises(ValueError, match="approved"):
        restarted.play("stages", DemoGame, "goal", runtime=sandbox)
    registry.approve(ident, registry.reports(ident)[0]["id"])
    with pytest.raises(ValueError, match="approval or runtime changed"):
        restarted.play("stages", DemoGame, "goal", runtime=sandbox)
    assert restarted.reset("stages", DemoGame)["reason"] == "manual_reset"


def test_plan_policy_selection_and_no_regression(tmp_path):
    profile = Profile(tmp_path)
    click = RelativeSkill(Anchor((7, 6, 1)), ExtendedAction.parse(dict(kind="click", point=[0, 0], button="left")))
    drag = RelativeSkill(Anchor((1, 6, 7)),
                         ExtendedAction.parse(dict(kind="drag", point=[0, 0], end=[1, 1], button="left", duration_ms=250)),
                         Anchor((1, 7, 2)))
    good = Plan("Complete", (PlanStep(click, "positive_reward"), PlanStep(drag, "positive_reward")))
    partial = Plan("Partial", (PlanStep(click, "positive_reward"),))
    store = PolicyStore(profile)
    result = store.select("moving", MovingPuzzle, "goal", plans=(partial, good))
    assert result["promoted"] == 1
    assert result["selected"]["plan"] == good.to_dict()
    assert not result["candidates"][0]["gate"]
    assert store.play("moving", MovingPuzzle, "goal", seed=77).plan_completed
    assert store.select("moving", MovingPuzzle, "goal", plans=(partial,))["promoted"] is None
    assert store.current()["id"] == 1


def test_unapproved_explicit_tool_is_not_executed(tmp_path):
    profile = Profile(tmp_path)
    registry = ToolRegistry(profile)
    ident = registry.stage("unapproved", "def decide(frame, keys): return None")
    sandbox = Mock(image=IMAGE)
    with pytest.raises(ValueError, match="approved"):
        PolicyStore(profile).select("stages", DemoGame, "goal", runtime=sandbox, tool_ids=(ident,))
    sandbox.propose.assert_not_called()


def test_concurrent_champion_change_aborts_selection(tmp_path, monkeypatch):
    from cvplay import policies
    profile = Profile(tmp_path)
    _, _, sandbox = approved_demo_tool(profile)
    store = PolicyStore(profile)
    original = policies.run_episode
    changed = False

    def concurrent(*args, **kwargs):
        nonlocal changed
        result = original(*args, **kwargs)
        if not changed:
            changed = True
            profile.promote([Skill(.5, .5, DemoGame.colors[0], 0, Action("s"))], 1, 0)
        return result

    monkeypatch.setattr(policies, "run_episode", concurrent)
    with pytest.raises(RuntimeError, match="Champion changed"):
        store.select("stages", DemoGame, "goal", runtime=sandbox)
    assert store.current() is None
    assert store.list()["runs"] == []
