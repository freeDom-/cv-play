import json
from pathlib import Path
import time
from unittest.mock import patch

import pytest
from PIL import Image

from cvplay.analysis import analyze_session
from cvplay.core import Action, Decision, Observation, Outcome, Skill
from cvplay.demo import DemoGame, ExplorationModel
from cvplay.engine import run_episode, train_iteration
from cvplay.models import OpenAIModel
from cvplay.storage import Profile, Recording


def test_learning_and_restart(tmp_path):
    p = Profile(tmp_path)
    result = train_iteration(DemoGame, p, ExplorationModel(), "discover", episodes=4)
    assert result["baseline"] == 0
    assert result["candidate_score"] == 3
    assert result["promoted"] == 1
    assert result["candidate_skills"] == 3
    assert result["improvements"]
    reloaded = Profile(tmp_path)
    version, skills = reloaded.champion()
    assert version == 1
    for seed in range(3):
        env = DemoGame()
        env.reset(seed)
        episode = run_episode(env, reloaded, None, "play", skills=skills, version=version)
        assert episode.terminal and episode.reward == 3 and episode.model_calls == 0
        report = analyze_session(tmp_path, episode.session)
        assert report["decision_sources"] == {"skill": 3}
        assert report["complete_recording"]
        path = tmp_path / "sessions" / episode.session
        assert list(path.glob("*.png"))
    second = train_iteration(DemoGame, reloaded, ExplorationModel(), "discover", episodes=4)
    assert second["promoted"] is None
    assert reloaded.champion()[0] == 1


@pytest.mark.parametrize("raw", [
    {"key": "f12"}, {"key": "a", "script": "dangerous"}, {"key": 5},
    {"key": "a", "hypothesis": 123}, {"key": "a", "skill": {"x": 0, "y": 0, "rgb": [1,2,3], "tolerance": 0, "key": "s"}},
    {"key": "a", "skill": {"x": -1, "y": 0, "rgb": [1,2,3], "tolerance": 0, "key": "a"}},
])
def test_invalid_decisions(raw):
    with pytest.raises(ValueError):
        Decision.parse(raw, ("a", "s"))


def test_unknown_and_contradictory_evidence_not_promoted(tmp_path):
    p = Profile(tmp_path)
    s = Skill(.5, .5, (1,2,3), 0, Action("a"))
    for i, reward in enumerate((None, 1, -1)):
        p.record("session", i, "before", "after", "a", "test", reward, s)
        assert len(p.candidates()) == (1 if i == 1 else 0)


def test_stale_observation_refuses_action_and_closes(tmp_path):
    class Old(DemoGame):
        closed = False
        def observe(self):
            return Observation(super().observe().png, time.monotonic() - 50)
        def act(self, action):
            pytest.fail("must not execute stale action")
        def close(self):
            self.closed = True
    env = Old()
    with pytest.raises(RuntimeError, match="Stale"):
        run_episode(env, Profile(tmp_path), ExplorationModel(), "test")
    assert env.closed


def test_changed_screen_refuses_action(tmp_path):
    class Changing(DemoGame):
        def observe(self):
            self.stage = (self.stage + 1) % 3
            return super().observe()
        def act(self, action):
            pytest.fail("must not execute stale action")
    r = run_episode(Changing(), Profile(tmp_path), ExplorationModel(), "test")
    assert r.steps == 0


def test_recording_quota_and_deduplication(tmp_path):
    r = Recording(tmp_path, max_bytes=1024)
    obs = Observation.from_image(Image.new("RGB", (10, 10)))
    assert r.frame(obs) == r.frame(obs)
    assert len(list(r.path.glob("*.png"))) == 1
    with pytest.raises(RuntimeError, match="quota"):
        r.event("large", text="x" * 1024)


def test_model_http_payload_and_limits():
    obs = DemoGame().observe()
    model = OpenAIModel("http://localhost:8080/v1", "vision", "test", max_calls=1)
    from io import BytesIO
    response = BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps({"key":"a","hypothesis":"test"})}}]}).encode())
    with patch.object(model.opener, "open", return_value=response) as mocked:
        assert model.decide(obs, ("a",), [], "goal").action == Action("a")
        req = mocked.call_args.args[0]
        payload = json.loads(req.data)
        assert req.full_url.endswith("/v1/chat/completions")
        assert payload["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
        with pytest.raises(RuntimeError, match="budget"):
            model.decide(obs, ("a",), [], "goal")
    with pytest.raises(ValueError, match="credentials"):
        OpenAIModel("http://remote.example/v1", "vision", "secret")


def test_invalid_session_id(tmp_path):
    with pytest.raises(ValueError):
        analyze_session(tmp_path, "../../etc/passwd")


def test_invalid_promotion(tmp_path):
    with pytest.raises(ValueError):
        Profile(tmp_path).promote([], 0, 0)


def test_conflicting_skills_do_not_execute(tmp_path):
    env = DemoGame()
    rgb = env.observe().pixel(.5, .5)
    skills = [Skill(.5, .5, rgb, 0, Action(key)) for key in ("a", "s")]
    result = run_episode(env, Profile(tmp_path), None, "play", skills=skills)
    assert result.steps == 0
