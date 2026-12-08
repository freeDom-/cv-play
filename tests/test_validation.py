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
    model = OpenAIModel("http://localhost:9000/v1","test",max_calls=3)
    calls = []
    def request(req):
        calls.append(req)
        model.calls += 1
        if req.get_method()=="GET":
            return b'{"data":[{"id":"test"}]}'
        data = json.loads(req.data)
        uri = data["messages"][1]["content"][1]["image_url"]["url"]
        assert uri.startswith("data:image/png;base64,")
        with Image.open(BytesIO(base64.b64decode(uri.split(",",1)[1]))) as image:
            assert image.size==(32,32)
            color = {(255,0,0):"red",(0,0,255):"blue"}[image.getpixel((0,0))]
        return json.dumps({"choices":[{"message":{"content":json.dumps({"color":color})}}]}).encode()
    monkeypatch.setattr(model,"_request",request)
    report = validation.validate_integrations(samples=1,model_factory=lambda:model,authorize_model=True)
    remote = report["checks"]["model"]
    assert report["passed"] and remote["status"]=="passed" and len(calls)==3
    assert remote["requests"]==3 and remote["vision_probes"]==[True,True]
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
