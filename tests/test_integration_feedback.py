import json
from argparse import Namespace
from io import BytesIO
from urllib.error import HTTPError

import pytest
from PIL import Image

from cvplay.core import Action, Observation, Skill
from cvplay.models import ModelRequestError, OpenAIModel, parse_object
from cvplay.model_config import register_model, configured_model
from cvplay.storage import Profile
from cvplay.engine import EVALUATION_SEEDS, train_iteration
from cvplay.demo import DemoGame, ExplorationModel


def test_model_json():
    assert parse_object('{"key":"a"}') == {"key":"a"}
    assert parse_object("\x60\x60\x60json\n{\"key\":\"a\"}\n\x60\x60\x60") == {"key":"a"}
    assert parse_object('Result: {"key":"a"}') == {"key":"a"}
    for bad in ('{"key":"a"} {"key":"b"}', '{"key":"a","key":"b"}', '[{"key":"a"}]', '{"x":NaN}'):
        with pytest.raises(ValueError):
            parse_object(bad)


def test_http_retry_and_auth(monkeypatch):
    model = OpenAIModel("http://127.0.0.1:1234/v1", "test", "secret", max_calls=4)
    monkeypatch.setattr("cvplay.models.time.sleep", lambda _: None)
    responses = [HTTPError(model.url, 429, "private", {}, BytesIO(b"secret")),
                 BytesIO(json.dumps({"choices":[{"message":{"content":"{\"key\":\"a\"}"}}]}).encode()),
                 HTTPError(model.url, 401, "private", {}, BytesIO(b"secret"))]
    def open_request(*args, **kwargs):
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response
    monkeypatch.setattr(model.opener, "open", open_request)
    obs = Observation.from_image(Image.new("RGB",(10,10)))
    assert model.decide(obs, ("a",), [], "test").action == Action("a")
    assert model.calls == 2 and model.decisions == 1
    with pytest.raises(ModelRequestError, match="HTTP 401") as err:
        model.decide(obs, ("a",), [], "test")
    assert "secret" not in str(err.value)
    assert model.calls == 3


def test_registry_no_key_persistence(tmp_path, monkeypatch):
    monkeypatch.setenv("CV_PLAY_TEST_KEY", "a-secret")
    profile = Profile(tmp_path)
    args = Namespace(endpoint="http://localhost:1234/v1", model="test", key_env="CV_PLAY_TEST_KEY",
                     timeout=None, deadline=None, retries=None, structured_json=None)
    register_model(profile, args)
    assert "a-secret" not in json.dumps(profile.setting("model_config"))
    args.endpoint = args.model = None
    model = configured_model(profile, args, max_calls=3)
    assert model.api_key == "a-secret" and model.timeout == 120


def test_composite_distinguishes_shared_pixel(tmp_path):
    a = Skill(.0,.0,(255,0,0),0,Action("a"))
    b = Skill(1.,1.,(0,0,255),0,Action("a"))
    composite = Skill(a.x,a.y,a.rgb,a.tolerance,a.action,(b,))
    image = Image.new("RGB",(2,2),"red")
    assert a.matches(Observation.from_image(image))
    assert not composite.matches(Observation.from_image(image))
    image.putpixel((1,1),(0,0,255))
    assert composite.matches(Observation.from_image(image))
    assert Skill.parse(composite.to_dict()) == composite
    profile = Profile(tmp_path)
    profile.record("session",0,"a","b","a","test",1,composite)
    assert profile.candidates() == [composite]
    assert Skill.parse(a.to_dict()) == a


def test_persistent_seed_reservation_and_rollback(tmp_path):
    profile = Profile(tmp_path)
    assert profile.evaluation_seeds(EVALUATION_SEEDS,(2,3)) == (2,3)
    assert profile.reserve_training_seeds(2,(2,3)) == 0
    assert Profile(tmp_path).reserve_training_seeds(2,(2,3)) == 4
    with pytest.raises(ValueError):
        profile.evaluation_seeds(EVALUATION_SEEDS,(8,9))
    skill = Skill(.5,.5,(0,0,0),0,Action("a"))
    first = profile.promote([skill],1,0)
    with pytest.raises(ValueError):
        profile.promote([skill],1,1)
    second = profile.promote([skill],1,1,expected_version=first,efficiency=(3,2,1,1))
    restored = profile.rollback(first, expected_version=second)
    assert restored > second and profile.champion() == (restored,[skill])
    assert profile.versions()[0]["details"]["restored"] == first


def test_training_reuses_no_seed_ranges(tmp_path):
    profile = Profile(tmp_path)
    first = train_iteration(DemoGame,profile,ExplorationModel(),"test",episodes=4)
    second = train_iteration(DemoGame,Profile(tmp_path),ExplorationModel(),"test",episodes=4)
    assert not set(first["training_seeds"]) & set(second["training_seeds"])
    assert first["evaluation_seeds"] == second["evaluation_seeds"]


def test_freshness_renewal_is_training_only(tmp_path):
    import time
    from cvplay.core import Decision
    from cvplay.engine import run_episode

    class SlowModel:
        def decide(self, obs, keys, history, goal):
            object.__setattr__(obs, "captured_at", time.monotonic()-60)
            return Decision(Action("s"))

    result = run_episode(DemoGame(), Profile(tmp_path / "train"), SlowModel(), "test",
                         max_steps=1, mode="train", refresh_unchanged=True)
    assert result.steps == 1
    with pytest.raises(RuntimeError, match="Stale observation"):
        run_episode(DemoGame(), Profile(tmp_path / "live"), SlowModel(), "test", max_steps=1)


def test_custom_seeds_rejected_by_experiments(tmp_path):
    from cvplay.experiments import Experiment, ExperimentStore
    profile = Profile(tmp_path)
    profile.evaluation_seeds(EVALUATION_SEEDS, (50,51))
    store = ExperimentStore(profile)
    skill = Skill(.5,.5,(0,0,0),0,Action("a"))
    spec = Experiment("stages","test",skill,"positive_reward",49,3)
    with pytest.raises(ValueError, match="overlap"):
        store.enqueue(spec)
