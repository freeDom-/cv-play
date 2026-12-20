from types import SimpleNamespace
import time
import pytest

from cvplay.app_service import Application
from cvplay.app_profiles import ManagedProfiles
from cvplay.core import Action, Decision
from cvplay.models import OpenAIModel
from cvplay.hybrid import run_hybrid
from test_hybrid import Game
from test_app_service import running, request
from test_app_training import call, wait


def test_model_config_preserves_cli_options(tmp_path,monkeypatch):
    store=ManagedProfiles(tmp_path)
    row=store.create({"label":"Demo","game":"stages","capabilities":None})
    _,profile=store.open(row["id"])
    config=dict(endpoint="http://127.0.0.1:8080/v1",model="old",key_env="CUSTOM_KEY",
                timeout=60,deadline=75,retries=1,structured_json=False,max_tokens=2048)
    profile.set_setting("model_config",config)
    monkeypatch.setenv("CUSTOM_KEY","do-not-expose")
    row=store.configure(row["id"],{"endpoint":config["endpoint"],"model":"new",
                                  "reasoning_effort":"high","reasoning_backend":"reasoning_effort"})
    assert row["model"]["reasoning_effort"]=="high"
    assert "key_env" not in row["model"]
    saved=profile.setting("model_config")
    assert saved["key_env"]=="CUSTOM_KEY" and saved["timeout"]==60 and saved["max_tokens"]==2048
    with pytest.raises(ValueError):
        store.configure(row["id"],{"endpoint":config["endpoint"],"model":"new",
                                  "reasoning_effort":"low","reasoning_backend":"chat_template_kwargs"})
    assert profile.setting("model_config")==saved


@pytest.mark.parametrize("timeout", [None, 20, 25])
def test_explicit_model_live_authorization_and_action(tmp_path,monkeypatch,timeout):
    calls=[]
    def decide(self,obs,keys,history,goal):
        self.calls+=1
        self.decisions+=1
        calls.append((self.reasoning_fields,self.timeout,self.deadline))
        return Decision(Action("s"))
    monkeypatch.setattr(OpenAIModel,"decide",decide)
    with running(tmp_path) as server:
        profile=call(server,"POST","profiles",{"label":"Demo","game":"stages","capabilities":None})
        target={"endpoint":"http://127.0.0.1:8080/v1","model":"test",
                "reasoning_effort":"low","reasoning_backend":"reasoning_effort"}
        body={"profile":profile["id"],"mode":"model","seconds":2,"window":None,
              "authorize":True,"catalog":[],"authorize_model":True,"max_requests":1,"model_target":target}
        path="/api/v1/live/start"
        assert request(server,"POST",path,body)[0]==400
        profile=call(server,"POST","profiles/"+profile["id"]+"/model",{"model":target})
        assert request(server,"POST",path,body|{"authorize_model":False})[0]==400
        assert request(server,"POST",path,body|{"max_requests":0})[0]==400
        assert request(server,"POST",path,body|{"model_target":target|{"model":"different"}})[0]==400
        if timeout:
            body.update(seconds=timeout+3, reasoning_options={"timeout":timeout,"revalidation":"exact"})
            assert request(server,"POST",path,body|{"seconds":timeout+2})[0]==400
            assert request(server,"POST",path,body|{"seconds":30,"reasoning_options":{"timeout":26,"revalidation":"exact"}})[0]==400
        assert not calls
        job=call(server,"POST","live/start",body)
        row=wait(server,job["id"])
        assert row["state"]=="complete",row
        assert row["result"]["reasoning_actions"]==1 and row["result"]["http_requests"]==1
        assert row["result"]["stop"]=="reasoning budget"
        assert calls==[({"reasoning_effort":"low"},timeout or 8,(timeout or 8)+2)]


def test_delayed_reasoning_requires_fresh_exact_recapture():
    def slow(obs):
        time.sleep(.12)
        return Action("a")
    env=Game()
    report=run_hybrid(env,[],slow,seconds=1,interval_ms=10,max_age_ms=30,
                      max_reasoning_age_ms=500,max_requests=1)
    assert report["reasoning_actions"]==1 and env.actions==[Action("a")]
    env=Game(changing=True)
    report=run_hybrid(env,[],slow,seconds=1,interval_ms=10,max_age_ms=30,
                      max_reasoning_age_ms=500,max_requests=1)
    assert not env.actions and report["stale_skips"]>0


def test_long_dialog_session_is_scoped_to_menu_clicks(tmp_path,monkeypatch):
    def abstain(self,obs,caps,history):
        self.calls += 1
        self.decisions += 1
        return Decision(None)
    monkeypatch.setattr(OpenAIModel,"decide_menu",abstain)
    with running(tmp_path) as server:
        profile=call(server,"POST","profiles",{"label":"Menu","game":"moving","capabilities":None})
        target={"endpoint":"http://127.0.0.1:8080/v1","model":"test"}
        configured=call(server,"POST","profiles/"+profile["id"]+"/model",{"model":target})
        body=dict(profile=profile["id"],mode="model",seconds=90,window=None,authorize=True,
                  catalog=[],authorize_model=True,max_requests=4,model_target=configured["model"],
                  model_intent="menu",reasoning_options=dict(timeout=25,revalidation="guarded_menu_dialog"))
        for override in ({"seconds":91},{"model_intent":"play","seconds":30}):
            assert request(server,"POST","/api/v1/live/start",body|override)[0]==400
        job=call(server,"POST","live/start",body)
        row=wait(server,job["id"])
        assert row["state"]=="complete",row
        assert row["result"]["stop"]=="model abstained"
