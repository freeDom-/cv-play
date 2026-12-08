import json

import pytest

from PIL import Image, ImageDraw

from cvplay.actions import ActionCapabilities, ExtendedAction, action_authorized
from cvplay.core import Action, Observation, Outcome
from cvplay.demo import ActionExplorationModel, PROBES
from cvplay.discovery import (AdaptiveActionModel, DURATIONS, MAX_PROPOSALS, MAX_STATES,
                              _directed_pairs, _drag_samples, proposals, visual_points)
from cvplay.engine import run_episode, train_iteration
from cvplay.markers import MarkerPuzzle
from cvplay.storage import Profile


def test_visual_regions_and_off_grid_proposals():
    env = MarkerPuzzle()
    obs = env.observe()
    points = visual_points(obs)
    assert points and .07 < points[0][0] < .19 and .60 < points[0][1] < .76
    candidates = list(proposals(obs, env.action_capabilities))
    assert candidates == list(proposals(obs, env.action_capabilities))
    assert len(candidates) == len(set(candidates)) <= MAX_PROPOSALS
    click = next(a for a in candidates if isinstance(a, ExtendedAction) and a.kind == "click")
    assert click.point == points[0]
    assert env.act(click).reward == 1
    assert any(a.kind == "hold" and a.duration_ms == 750
               for a in candidates if isinstance(a, ExtendedAction))


def test_uniform_frame_fallback_and_all_capability_families():
    obs = Observation.from_image(Image.new("RGB", (320, 240), "black"))
    assert visual_points(obs) == ()
    caps = ActionCapabilities(("a", "s", "d"), ("hold", "chord", "move", "click", "scroll", "drag"),
                              ("left", "right"))
    actions = list(proposals(obs, caps))
    assert len(actions) <= MAX_PROPOSALS
    assert all(action_authorized(caps, a) for a in actions)
    assert {a.kind for a in actions if isinstance(a, ExtendedAction)} == set(caps.extended)
    assert any(a.kind == "click" and a.point == (.125, .125)
               for a in actions if isinstance(a, ExtendedAction))
    assert list(proposals(obs, ActionCapabilities(("a",)))) == [Action("a")]


def test_only_positive_native_feedback_can_replay_and_emit_skill():
    model = AdaptiveActionModel()
    env = MarkerPuzzle()
    obs = env.observe()
    caps = ActionCapabilities(("space",), ("hold",))
    first = model.decide_action(obs, caps, [], "")
    model.observe_outcome(obs, first.action, Outcome(10), "visual_proxy")
    second = model.decide_action(obs, caps, [], "")
    assert second.action != first.action and second.skill is None
    model.observe_outcome(obs, second.action, Outcome(), "native")
    third = model.decide_action(obs, caps, [], "")
    assert third.action not in (first.action, second.action) and third.skill is None
    model.observe_outcome(obs, third.action, Outcome(1), "native")
    env.reset(1)
    model.decide_action(env.observe(), caps, [], "")
    replay = model.decide_action(obs, caps, [], "")
    assert replay.action == third.action and replay.skill.matches(obs)
    # Revoked scope must not replay a learned action.
    restricted = model.decide_action(obs, ActionCapabilities(("space",)), [], "")
    assert restricted.action is None
    model.observe_outcome(obs, third.action, Outcome(-1), "native")
    assert model.decide_action(obs, caps, [], "").action != third.action


def test_state_and_trial_budgets_are_bounded():
    model = AdaptiveActionModel()
    caps = ActionCapabilities(("a",))
    for i in range(MAX_STATES):
        obs = Observation.from_image(Image.new("RGB", (8, 8), (i, 0, 0)))
        action = model.decide_action(obs, caps, [], "").action
        model.observe_outcome(obs, action, Outcome(-1), "native")
        assert model.decide_action(obs, caps, [], "").action is None
    obs = Observation.from_image(Image.new("RGB", (8, 8), (255, 0, 0)))
    assert model.decide_action(obs, caps, [], "").action is None
    assert len(model.attempts) == MAX_STATES


def test_adaptive_fixture_train_and_frozen_replay(tmp_path):
    old = train_iteration(MarkerPuzzle, Profile(tmp_path / "finite"), ActionExplorationModel(),
                          "goal", episodes=6)
    assert old["promoted"] is None and old["candidate_score"] == 0
    profile = Profile(tmp_path / "adaptive")
    result = train_iteration(MarkerPuzzle, profile, AdaptiveActionModel(), "goal", episodes=6)
    assert result["promoted"] == 1 and result["candidate_score"] == 3
    version, skills = Profile(profile.root).champion()
    assert len(skills) == 3
    for seed in range(3):
        env = MarkerPuzzle()
        env.reset(seed)
        replay = run_episode(env, profile, None, "goal", skills=skills, version=version)
        assert replay.terminal and replay.reward == 3 and replay.steps == 3
        assert replay.model_calls == replay.http_requests == replay.tool_calls == 0


def test_marker_cli_workflows(tmp_path, capsys):
    from cvplay.cli import main
    prefix = ["--profile", str(tmp_path / "markers")]
    main(prefix + ["train-demo", "--game", "markers", "--offline", "--explorer", "adaptive", "--episodes", "6", "--iterations", "1"])
    assert json.loads(capsys.readouterr().out)["promoted"] == 1
    main(prefix + ["play-demo", "--game", "markers", "--seed", "2"])
    assert json.loads(capsys.readouterr().out)["terminal"]
    main(prefix + ["experiment-propose", "--game", "markers"])
    ids = json.loads(capsys.readouterr().out)
    assert len(ids) == 3
    main(prefix + ["experiment-run", ids[0], "--game", "markers", "--limit", "3"])
    assert json.loads(capsys.readouterr().out)["counts"]["supported"] == 1


def test_cli_explorer_selection_and_profile_guard(tmp_path, capsys, monkeypatch):
    from cvplay.cli import main
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        main(["train-demo", "--game", "markers", "--explorer", "adaptive"])
    with pytest.raises(SystemExit):
        main(["--profile", str(tmp_path / "stages"), "train-demo", "--explorer", "adaptive"])
    prefix = ["--profile", str(tmp_path / "finite")]
    main(prefix + ["train-demo", "--game", "markers", "--offline", "--explorer", "finite",
                   "--episodes", "6", "--iterations", "1"])
    result = json.loads(capsys.readouterr().out)
    assert result["promoted"] is None and result["candidate_score"] == 0


def test_drag_search_spreads_budget_across_paths_durations_and_buttons():
    obs = MarkerPuzzle().observe()
    caps = ActionCapabilities(("a", "s", "d"), ("hold", "chord", "move", "click", "scroll", "drag"),
                              ("left", "right", "middle"))
    # Within the first 60 total proposals, drag gets only a small share.
    early = list(proposals(obs, caps))[:60]
    drags = [a for a in early if isinstance(a, ExtendedAction) and a.kind == "drag"]
    assert len({(a.point, a.end) for a in drags}) >= 3
    assert len({a.duration_ms for a in drags}) >= 2
    assert {a.button for a in drags} == set(caps.buttons)
    env = MarkerPuzzle()
    env.reset(2)
    obs = env.observe()
    first_drag = next(a for a in proposals(obs, env.action_capabilities)
                      if isinstance(a, ExtendedAction) and a.kind == "drag")
    assert env.act(first_drag).reward == 1


def test_off_grid_layout_aliases_do_not_replay_stale_pointer_action():
    def frame(bounds, color="yellow"):
        image = Image.new("RGB", (320, 240), "black")
        ImageDraw.Draw(image).rectangle(bounds, fill=color)
        return Observation.from_image(image)
    first = frame((22, 145, 58, 181))
    moved = frame((258, 27, 290, 53))
    recolored = frame((22, 145, 58, 181), "red")
    assert first.pixels(PROBES) == moved.pixels(PROBES) == recolored.pixels(PROBES)
    model = AdaptiveActionModel()
    caps = ActionCapabilities((), ("click",), ("left",))
    initial = model.decide_action(first, caps, [], "")
    model.observe_action_outcome(first, initial.action, Outcome(1), "native")
    other = model.decide_action(moved, caps, [], "")
    assert other.action.point != initial.action.point and other.skill is None
    model.observe_action_outcome(moved, other.action, Outcome(1), "native")
    color_trial = model.decide_action(recolored, caps, [], "")
    assert color_trial.skill is None
    assert len(model.attempts) == 3
    for obs, action in ((first, initial.action), (moved, other.action)):
        replay = model.decide_action(obs, caps, [], "")
        assert replay.action == action
        assert replay.skill is None  # fixed probe rules cannot distinguish these layouts


def test_exact_proposal_budget_exhaustion():
    obs = Observation.from_image(Image.new("RGB", (32, 24), "black"))
    caps = ActionCapabilities((), ("move", "scroll", "drag"), ("left",))
    model = AdaptiveActionModel()
    seen = set()
    for _ in range(MAX_PROPOSALS):
        decision = model.decide_action(obs, caps, [], "")
        assert decision.action is not None and decision.action not in seen
        seen.add(decision.action)
        model.observe_action_outcome(obs, decision.action, Outcome(-1), "native")
    assert model.decide_action(obs, caps, [], "").action is None
    assert len(next(iter(model.attempts.values()))) == MAX_PROPOSALS


@pytest.mark.parametrize("point_count", [0, 1, 2, 4])
@pytest.mark.parametrize("buttons", [(), ("left",), ("left", "right", "middle")])
def test_drag_sample_schedule_is_complete_and_unique(point_count, buttons):
    points = tuple((i / 4, .5) for i in range(point_count))
    pairs = _directed_pairs(points)
    samples = list(_drag_samples(pairs, buttons))
    expected = {(p, q, duration, button)
                for p, q in pairs for duration in DURATIONS for button in buttons}
    assert set(samples) == expected
    assert len(samples) == len(expected)
    if pairs and buttons:
        initial = min(3, len(pairs))
        assert [(p, q) for p, q, _, _ in samples[:initial]] == list(pairs[:initial])
