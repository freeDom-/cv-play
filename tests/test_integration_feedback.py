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


def test_http_request_counter_ignores_dynamic_mock(tmp_path):
    from unittest.mock import Mock
    from cvplay.core import Decision
    from cvplay.engine import run_episode
    model = Mock()
    model.decide.return_value = Decision(Action("s"))
    result = run_episode(DemoGame(), Profile(tmp_path), model, "test", max_steps=1)
    assert result.model_calls == 1 and result.http_requests == 0


def test_http_retry_budget_and_deadline(monkeypatch):
    from urllib.error import URLError
    model = OpenAIModel("http://localhost:1234/v1","test",max_calls=2,retries=5)
    monkeypatch.setattr("cvplay.models.time.sleep", lambda _: None)
    def fail(*args, **kwargs):
        raise URLError("private credential")
    monkeypatch.setattr(model.opener,"open",fail)
    obs = Observation.from_image(Image.new("RGB",(2,2)))
    with pytest.raises(ModelRequestError, match="connection error") as err:
        model.decide(obs,("a",),[],"test")
    assert model.calls == 2 and "private credential" not in str(err.value)
    model = OpenAIModel("http://localhost:1234/v1","test",deadline=1)
    def throttled(*args, **kwargs):
        raise HTTPError(model.url,429,"",{"Retry-After":"60"},BytesIO())
    monkeypatch.setattr(model.opener,"open",throttled)
    with pytest.raises(ModelRequestError,match="retry exceeds deadline"):
        model.decide(obs,("a",),[],"test")
    assert model.calls == 1


def test_real_local_http_contract():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    import base64

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def respond(self,status,payload):
            body=json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            if self.headers.get("Authorization") != "Bearer local-test":
                self.respond(401,{})
            else:
                self.respond(200,{"data":[{"id":"test"}]})
        def do_POST(self):
            if self.headers.get("Authorization") != "Bearer local-test":
                self.respond(401,{})
                return
            data=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert data["response_format"] == {"type":"json_object"}
            url=data["messages"][1]["content"][1]["image_url"]["url"]
            with Image.open(BytesIO(base64.b64decode(url.split(",",1)[1]))) as image:
                color="red" if image.getpixel((0,0)) == (255,0,0) else "blue"
            self.respond(200,{"choices":[{"message":{"content":json.dumps({"color":color})}}]})

    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    thread=Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:
        model=OpenAIModel(f"http://127.0.0.1:{server.server_port}/v1","test","local-test",
                          structured_json=True,timeout=5,max_calls=3)
        result=model.check()
        assert result["listed"] and result["vision_probe_passed"] and result["requests"] == 3
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_composite_batch_matching_and_compaction():
    from cvplay.core import matching_skills, compact_skills
    a=Skill(0,0,(255,0,0),0,Action("a"))
    b=Skill(1,1,(255,0,0),0,Action("a"))
    composite=Skill(a.x,a.y,a.rgb,a.tolerance,a.action,(b,))
    frame=Observation.from_image(Image.new("RGB",(2,2),"red"))
    assert matching_skills(frame,[a,composite]) == [a,composite]
    assert compact_skills([a,composite]) == [a]


def test_opt_in_efficiency_promotion_end_to_end(tmp_path):
    from cvplay.core import Decision
    profile=Profile(tmp_path)
    skills=[Skill(.5,.5,rgb,0,Action(key)) for rgb,key in zip(DemoGame.colors,("s","d","a"))]
    first=skills[0]
    extra=Skill(first.x,first.y,first.rgb,0,first.action,
                (Skill(.25,.25,first.rgb,0,first.action),))
    for i,skill in enumerate(skills+[extra]):
        profile.record("session",i,"a","b",skill.action.key,"",1,skill)
    version=profile.promote(skills+[extra],3,0)

    class Stop:
        def decide(self,*args):
            return Decision(None)

    result=train_iteration(DemoGame,profile,Stop(),"test",episodes=1,allow_efficient_ties=True)
    assert result["baseline"] == result["candidate_score"] == 3
    assert result["promoted"] > version
    assert len(profile.champion()[1]) == 3


def test_explicit_training_seed_advances_cursor(tmp_path):
    profile=Profile(tmp_path)
    assert profile.reserve_training_seeds(2,(100,),explicit=20) == 20
    assert Profile(tmp_path).reserve_training_seeds(2,(100,)) == 22


def test_json_rejects_overflow_and_nested_duplicates():
    for text in ('{"x":1e999}', '{"skill":{"x":1,"x":2}}'):
        with pytest.raises(ValueError):
            parse_object(text)


def test_composite_discovery_train_promote_and_replay(tmp_path):
    from PIL import ImageDraw
    from cvplay.core import Outcome
    from cvplay.engine import run_episode

    class SharedCueGame:
        allowed_keys=("a","s")

        def __init__(self):
            self.reset(0)

        def reset(self, seed):
            self.stage=seed%4
            self.completed=0

        def observe(self):
            colors=((220,40,40),(40,80,220))
            image=Image.new("RGB",(32,32),colors[self.stage//2])
            ImageDraw.Draw(image).rectangle((16,0,31,31),fill=colors[self.stage%2])
            return Observation.from_image(image)

        def act(self,action):
            correct="a" if self.stage in (0,3) else "s"
            if action.key != correct:
                return Outcome(-1,False)
            self.stage=(self.stage+1)%4
            self.completed+=1
            return Outcome(1,self.completed==4)

        def close(self):
            pass

    profile=Profile(tmp_path)
    report=train_iteration(SharedCueGame,profile,ExplorationModel(),"discover",episodes=4)
    assert report["promoted"] == 1 and report["candidate_score"] == 4
    assert report["coverage"] == dict(training_initial_frames=4,evaluation_initial_frames=4,
                                      shared_initial_frames=4,evaluation_episodes=4)
    version,skills=Profile(tmp_path).champion()
    assert len(skills) == 4 and all(s.additional for s in skills)
    for seed in range(4):
        env=SharedCueGame()
        env.reset(seed)
        result=run_episode(env,profile,None,"play",skills=skills,version=version)
        assert result.terminal and result.reward == 4 and result.model_calls == 0


def test_paired_evaluation_checks_initial_state(tmp_path):
    from cvplay.core import Decision
    class DriftingGame(DemoGame):
        resets=0
        def reset(self,seed):
            super().reset(seed)
            if seed in EVALUATION_SEEDS:
                type(self).resets+=1
                if type(self).resets > len(EVALUATION_SEEDS):
                    self.stage=(self.stage+1)%3

    class Stop:
        def decide(self,*args):
            return Decision(None)

    profile=Profile(tmp_path)
    with pytest.raises(ValueError,match="initial frames differ"):
        train_iteration(DriftingGame,profile,Stop(),"test",episodes=1)
    assert profile.champion() == (None,[])
