import base64
import json
from io import BytesIO

import pytest
from PIL import Image

from cvplay import validation
from cvplay.cli import main
from cvplay.core import Observation, Outcome
from cvplay.models import OpenAIModel, ModelRequestError


def test_local_report_and_cli(tmp_path,capsys):
    path = tmp_path/"unused"
    main(["--profile",str(path),"integration-validate","--samples","2"])
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] and report["schema_version"] == 1
    assert not report["native_delivery_verified"] and not report["game_learning_verified"]
    assert report["checks"]["native"]["status"] == report["checks"]["model"]["status"] == "not_requested"
    for stats in report["checks"]["local"]["latency"].values():
        assert stats["count"] == 2
        assert 0 <= stats["min_ms"] <= stats["median_ms"] <= stats["max_ms"]
    assert not path.exists()


def test_explicit_authorization_before_any_probe(monkeypatch):
    def forbidden(*args,**kwargs):
        pytest.fail("Probe unexpectedly ran")
    monkeypatch.setattr(validation,"local_validation",forbidden)
    for kwargs in ({"model_factory":forbidden},{"authorize_model":True},{"hwnd":1},
                   {"authorize_window":True},{"key":"a"},{"hwnd":1,"authorize_window":True,"key":"f12"},
                   {"samples":True}):
        with pytest.raises(ValueError):
            validation.validate_integrations(**kwargs)
    with pytest.raises(ValueError):
        validation.model_validation(forbidden)
    with pytest.raises(ValueError):
        validation.native_validation(1)


def test_model_probe_uses_synthetic_images_and_reports_timings(monkeypatch):
    model = OpenAIModel("http://localhost:9000/v1","test",max_calls=5)
    calls = []
    def request(req, **limits):
        if req.get_method()=="POST":
            assert limits["attempt_limit"]>=1 and limits["end"]>0
        calls.append(req)
        model.calls += 1
        if req.get_method()=="GET":
            return b'{"data":[{"id":"test"}]}'
        data = json.loads(req.data)
        uri = data["messages"][1]["content"][1]["image_url"]["url"]
        assert uri.startswith("data:image/png;base64,")
        with Image.open(BytesIO(base64.b64decode(uri.split(",",1)[1]))) as image:
            if image.size==(32,32):
                answer = {"color":{(255,0,0):"red",(0,0,255):"blue"}[image.getpixel((0,0))]}
            else:
                assert image.size==(80,48)
                answer = {"key":"left" if image.getpixel((15,20))==(240,216,32) else "right","skill":None}
        return json.dumps({"choices":[{"message":{"content":json.dumps(answer)}}]}).encode()
    monkeypatch.setattr(model,"_request",request)
    report = validation.validate_integrations(samples=1,model_factory=lambda:model,authorize_model=True)
    remote = report["checks"]["model"]
    assert report["passed"] and remote["status"]=="passed" and len(calls)==5
    assert remote["requests"]==5 and remote["vision_probes"]==[True,True]
    assert remote["action_probes"]==[True,True]
    assert len(remote["latency"]["action_request_ms"])==2
    assert len(remote["latency"]["vision_request_ms"])==2
    assert remote["latency"]["includes_network_and_retries"]


def test_failed_model_report_does_not_expose_exception():
    def failed():
        raise ModelRequestError("secret",status=401)
    result = validation.validate_integrations(samples=1,model_factory=failed,authorize_model=True)
    assert not result["passed"] and result["checks"]["model"]["http_status"]==401
    assert "secret" not in json.dumps(result)


def test_unsupported_native_is_not_a_pass(monkeypatch):
    monkeypatch.setattr(validation,"_native_supported",lambda:False)
    result = validation.validate_integrations(samples=1,hwnd=123,authorize_window=True)
    assert not result["passed"]
    assert result["checks"]["native"]["status"]=="unsupported"


@pytest.mark.parametrize("fail_after",[False,True])
def test_native_dispatch_is_at_most_one_and_cleanup_is_guaranteed(monkeypatch,fail_after):
    from cvplay import windows
    instances = []
    class Fake:
        def __init__(self,hwnd,keys,**kwargs):
            self.keys = keys
            self.taps = 0
            self.closed = False
            instances.append(self)
        def observe(self):
            if self.taps and fail_after:
                raise RuntimeError("private window name")
            return Observation.from_image(Image.new("RGB",(32,32),"blue" if self.taps else "red"))
        def act(self,action):
            assert action.key in self.keys
            self.taps += 1
            return Outcome()
        def close(self):
            self.closed=True
    monkeypatch.setattr(validation,"_native_supported",lambda:True)
    monkeypatch.setattr(windows,"WindowsGame",Fake)
    result = validation.native_validation(1,key="a",samples=3,authorize=True)
    assert result["status"]==("failed" if fail_after else "passed")
    assert result["tap_attempted"] and result["tap_dispatched"] and not result["delivery_verified"]
    assert result["latency"]["capture"]["count"]==3 and result["latency"]["dispatch"]["count"]==1
    assert instances[0].closed and instances[0].taps==1
    assert "private window name" not in json.dumps(result)
    capture = validation.native_validation(1,samples=1,authorize=True)
    assert capture["status"]=="passed" and not capture["tap_attempted"]
    assert instances[1].taps==0 and instances[1].closed


def test_stop_sentinel_appearing_during_focus_is_structured(tmp_path,monkeypatch):
    from cvplay import windows
    stop = tmp_path/"stop"
    monkeypatch.setattr(validation,"_native_supported",lambda:True)
    monkeypatch.setattr(windows,"WindowsGame",lambda *a,**k: pytest.fail("Native session was opened"))
    result = validation.validate_integrations(samples=1,hwnd=1,key="a",authorize_window=True,
                    stop_file=stop,before_native=lambda:stop.touch())
    assert not result["passed"]
    assert result["checks"]["native"]["status"]=="failed"
    assert not result["checks"]["native"]["tap_attempted"]


def test_cli_model_options_and_read_only_config(tmp_path,monkeypatch,capsys):
    from cvplay import cli
    from cvplay.storage import Profile
    profile = Profile(tmp_path)
    profile.set_setting("model_config",{"test":"configuration"})
    class Fake:
        def check(self,*,include_timings,include_action_probe):
            assert include_timings and include_action_probe
            return dict(vision_probe_passed=True,listed=True,vision_probes=[True,True],
                        requests=5,action_probe_passed=True,action_probes=[True,True],latency={"vision_request_ms":[1,2]},
                        structured_json_requested=False)
    def configured(p,args,*,max_calls):
        assert isinstance(p,validation.ReadOnlyModelProfile)
        assert p.setting("model_config")=={"test":"configuration"}
        assert args.timeout==2 and args.deadline==4 and args.retries==0
        assert max_calls==30
        return Fake()
    monkeypatch.setattr(cli,"configured_model",configured)
    main(["--profile",str(tmp_path),"integration-validate","--model-probe","--authorize-model",
          "--timeout","2","--deadline","4","--retries","0"])
    assert json.loads(capsys.readouterr().out)["passed"]
    with pytest.raises(SystemExit) as exc:
        main(["integration-validate","--timeout","2"])
    assert exc.value.code==2


def test_invalid_action_probe_fails_without_executing(monkeypatch):
    model = OpenAIModel("http://localhost:9000/v1","test")
    monkeypatch.setattr(model,"_request",lambda req:b'{"data":[{"id":"test"}]}')
    answers = iter([{"color":"red"},{"color":"blue"},{"key":"f12"},{"key":"left","skill":{"bad":1}}])
    monkeypatch.setattr(model,"_chat",lambda *a,**k:next(answers))
    report = validation.model_validation(lambda:model,authorize=True)
    assert report["status"]=="failed" and report["vision_probes"]==[True,True]
    assert report["action_probes"]==[False,False]


def test_legacy_model_check_does_not_request_action_probes(monkeypatch):
    model = OpenAIModel("http://localhost:9000/v1","test")
    monkeypatch.setattr(model,"_request",lambda req:b'{"data":[{"id":"test"}]}')
    answers = iter([{"color":"red"},{"color":"blue"}])
    monkeypatch.setattr(model,"_chat",lambda *a,**k:next(answers))
    result = model.check()
    assert result["vision_probe_passed"]
    assert "action_probes" not in result and "latency" not in result
