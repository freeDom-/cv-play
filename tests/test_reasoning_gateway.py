"""Regression fixtures for the observed F10–F12 provider responses."""
import json
from argparse import Namespace
from io import BytesIO
from urllib.error import HTTPError

import pytest
from PIL import Image

from cvplay.actions import ActionCapabilities
from cvplay.core import Observation
from cvplay.model_config import configured_model, register_model
from cvplay.models import OpenAIModel, ModelRequestError, action_system
from cvplay.storage import Profile

CLICK = {"kind":"click","button":"left","point":[.25,.5]}
CUE = {"x":.25,"y":.5,"rgb":[0,0,0],"tolerance":0}
SKILL = {"schema_version":3,"all":[CUE],"action":CLICK}
CAPS = ActionCapabilities((),("click",),("left",))


def frame():
    return Observation.from_image(Image.new("RGB",(32,32)))


def completion(content, reason="stop", tokens=10, reasoning=0):
    return BytesIO(json.dumps({"choices":[{"finish_reason":reason,
        "message":{"content":content,"reasoning_content":"private scratchpad"}}],
        "usage":{"completion_tokens":tokens,"completion_tokens_details":{"reasoning_tokens":reasoning}}}).encode())


def mock_responses(monkeypatch, model, responses):
    payloads=[]
    def request(req, **kwargs):
        payloads.append(json.loads(req.data))
        item=responses.pop(0)
        if isinstance(item,Exception):
            raise item
        return item
    monkeypatch.setattr(model.opener,"open",request)
    monkeypatch.setattr("cvplay.models.time.sleep",lambda _:None)
    return payloads


def test_structured_auto_fallback_and_cache(monkeypatch):
    model=OpenAIModel("http://localhost:1234/v1","test",structured_json_mode="auto")
    valid=json.dumps({"key":"a"})
    payloads=mock_responses(monkeypatch,model,[
        HTTPError(model.url,502,"private",{},BytesIO()),completion(valid),completion(valid)])
    for _ in range(2):
        assert model.decide(frame(),("a",),[],"test").action.key=="a"
    assert "response_format" in payloads[0]
    assert all("response_format" not in p for p in payloads[1:])
    assert model.calls==3 and model.decisions==2
    assert model.structured_fallbacks==1 and not model.structured_json_effective


def test_required_and_auth_do_not_downgrade(monkeypatch):
    for status, mode in ((502,"required"),(401,"auto")):
        model=OpenAIModel("http://localhost:1234/v1","test",structured_json_mode=mode,retries=0)
        payloads=mock_responses(monkeypatch,model,[HTTPError(model.url,status,"private",{},BytesIO())])
        with pytest.raises(ModelRequestError,match=f"HTTP {status}"):
            model.decide(frame(),("a",),[],"test")
        assert len(payloads)==1 and model.structured_json_effective


def test_failed_plain_does_not_cache(monkeypatch):
    model=OpenAIModel("http://localhost:1234/v1","test",structured_json_mode="auto",retries=1)
    mock_responses(monkeypatch,model,[HTTPError(model.url,502,"",{},BytesIO()),completion("invalid")])
    with pytest.raises(ModelRequestError,match="Invalid or ambiguous"):
        model.decide(frame(),("a",),[],"test")
    assert model.structured_json_effective and model.structured_fallbacks==0


def test_reasoning_truncation_and_shared_attempts(monkeypatch):
    model=OpenAIModel("http://localhost:1234/v1","test",reasoning_effort="low",
                      max_tokens=1000,max_retry_tokens=8192,structured_json_mode="auto",retries=2)
    payloads=mock_responses(monkeypatch,model,[HTTPError(model.url,502,"",{},BytesIO()),
        completion("","length",1000,1000),completion(json.dumps({"action":CLICK}),tokens=1500,reasoning=1400)])
    decision=model.decide_action(frame(),CAPS,[],"test")
    assert decision.action.to_dict()==CLICK
    assert [p["max_tokens"] for p in payloads]==[1000,1000,2048]
    assert all(p["reasoning_effort"]=="low" for p in payloads)
    assert model.calls==3 and model.decisions==1 and model.token_retries==1
    assert model.telemetry()["reasoning_tokens"]==2400


def test_truncated_json_never_executes_and_error_is_sanitized(monkeypatch):
    model=OpenAIModel("http://localhost:1234/v1","test",adaptive_tokens=False,max_tokens=1000)
    mock_responses(monkeypatch,model,[completion('{"key":"a"}',"length",1000,1000)])
    with pytest.raises(ModelRequestError,match="finish_reason=length") as err:
        model.decide(frame(),("a",),[],"test")
    assert "reasoning_tokens=1000" in str(err.value)
    assert "private scratchpad" not in str(err.value) and model.calls==1


def test_shared_deadline(monkeypatch):
    model=OpenAIModel("http://localhost:1234/v1","test",deadline=1,structured_json_mode="auto")
    clock=[0.]
    monkeypatch.setattr("cvplay.models.time.monotonic",lambda:clock[0])
    def open_request(req,**kwargs):
        clock[0]=2.
        raise HTTPError(model.url,502,"",{},BytesIO())
    monkeypatch.setattr(model.opener,"open",open_request)
    with pytest.raises(ModelRequestError):
        model.decide(frame(),("a",),[],"test")
    assert model.calls==1


@pytest.mark.parametrize("effort,backend,expected",[
    ("auto","auto",{}),("low","reasoning_effort",{"reasoning_effort":"low"}),
    ("low","reasoning",{"reasoning":{"effort":"low"}}),
    ("off","auto",{"chat_template_kwargs":{"enable_thinking":False}})])
def test_reasoning_payload(effort,backend,expected,monkeypatch):
    model=OpenAIModel("http://localhost:1234/v1","test",reasoning_effort=effort,reasoning_backend=backend)
    payloads=mock_responses(monkeypatch,model,[completion('{"key":"a"}')])
    model.decide(frame(),("a",),[],"test")
    assert {k:v for k,v in payloads[0].items() if k in ("reasoning_effort","reasoning","chat_template_kwargs")}==expected


def test_profile_legacy_and_overrides(tmp_path):
    profile=Profile(tmp_path)
    old=dict(endpoint="http://localhost:1234/v1",model="test",key_env="CV_PLAY_API_KEY",
             timeout=120,deadline=300,retries=2,structured_json=True)
    profile.set_setting("model_config",old)
    args=Namespace(endpoint=None,model=None)
    model=configured_model(profile,args,max_calls=6)
    assert model.structured_json_mode=="required" and model.reasoning_fields=={}
    args.structured_json_mode="auto"
    args.reasoning_effort="off"
    args.max_tokens=2048
    model=configured_model(profile,args,max_calls=6)
    assert model.structured_json_mode=="auto" and model.max_tokens==2048
    assert profile.setting("model_config")==old
    args.endpoint=old["endpoint"]
    args.model=old["model"]
    args.key_env=old["key_env"]
    saved=register_model(profile,args)
    assert saved["reasoning_effort"]=="off" and saved["max_tokens"]==2048
    args.endpoint=args.model=None
    args.structured_json_mode=None
    args.structured_json=False
    assert configured_model(profile,args,max_calls=6).structured_json_mode=="off"


@pytest.mark.parametrize("raw",[
    {"schema_version":3,"all":[CUE],"action":CLICK,"hypothesis":"test"},
    {"schema_version":3,"all":[CUE],"action":CLICK,"skill":SKILL},
    {"action":CLICK,"skill":{"schema_version":2,"all":[CUE],"key":None}},
    {"action":CLICK,"skill":SKILL}])
def test_reported_skill_shapes(raw):
    decision=CAPS.parse_decision(raw,frame())
    assert decision.action.to_dict()==CLICK and decision.skill.to_dict()==SKILL


@pytest.mark.parametrize("raw",[
    {"schema_version":3,"all":[CUE],"action":CLICK,"skill":None},
    {"action":CLICK,"skill":{"schema_version":2,"all":[CUE],"key":"a"}},
    {"action":CLICK,"skill":{"schema_version":999,"all":[CUE]}},
    {"schema_version":3,"all":[CUE],"action":CLICK,"extra":"x"},
    {"action":dict(CLICK,button="right"),"skill":None},
    {"action":CLICK,"skill":dict(SKILL,action=dict(CLICK,point=[.9,.9]))}])
def test_ambiguous_or_unauthorized_responses_rejected(raw):
    with pytest.raises(ValueError):
        CAPS.parse_decision(raw,frame())


def test_capability_prompt():
    prompt=action_system(CAPS)
    assert "schema_version: 2" not in prompt and 'kind: "hold"' not in prompt
    assert "NEST" in prompt and "schema_version: 3" in prompt and "schema_version: 4" in prompt
    assert "schema_version: 3" not in action_system(ActionCapabilities(("a",)))
    assert "schema_version: 4" not in action_system(ActionCapabilities(("a",),("hold",)))
