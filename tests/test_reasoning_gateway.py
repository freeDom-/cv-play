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
    assert [p["max_tokens"] for p in payloads]==[1000,1000,8192]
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


def test_invalid_duplicate_is_not_hidden_by_numeric_equality():
    raw=dict(schema_version=3,all=[CUE],action=CLICK,
             skill=dict(SKILL,schema_version=3.0))
    with pytest.raises(ValueError):
        CAPS.parse_decision(raw,frame())


def test_adaptive_ceiling_used_on_final_attempt(monkeypatch):
    model=OpenAIModel("http://localhost:1234/v1","test",max_tokens=1000,retries=2)
    responses=[completion("","length",1000,1000),completion("","length",2048,2048),
               completion('{"key":"a"}',tokens=4138,reasoning=4052)]
    payloads=mock_responses(monkeypatch,model,responses)
    assert model.decide(frame(),("a",),[],"test").action.key=="a"
    assert [p["max_tokens"] for p in payloads]==[1000,2048,8192]


def test_transport_retries_consume_same_completion_budget(monkeypatch):
    model=OpenAIModel("http://localhost:1234/v1","test",max_tokens=1000,retries=1)
    responses=[HTTPError(model.url,429,"",{},BytesIO()),completion("","length",1000,1000)]
    mock_responses(monkeypatch,model,responses)
    with pytest.raises(ModelRequestError,match="finish_reason=length"):
        model.decide(frame(),("a",),[],"test")
    assert model.calls==2 and model.token_retries==0


def test_local_http_gateway_full_f10_f11_f12_path(tmp_path):
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    from threading import Thread
    from cvplay.cli import main
    from cvplay.engine import run_episode
    from cvplay.analysis import analyze_session
    from cvplay.core import Outcome

    payloads=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass
        def respond(self,status,payload):
            body=json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def do_POST(self):
            data=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            payloads.append(data)
            if data.get("response_format"):
                self.respond(502,{})
            elif data["max_tokens"]<4000:
                self.respond(200,{"choices":[{"finish_reason":"length",
                    "message":{"content":"","reasoning_content":"private scratchpad"}}],
                    "usage":{"completion_tokens":1000,"completion_tokens_details":{"reasoning_tokens":1000}}})
            else:
                self.respond(200,{"choices":[{"finish_reason":"stop",
                    "message":{"content":json.dumps({"schema_version":3,"all":[CUE],"action":CLICK})}}],
                    "usage":{"completion_tokens":4100,"completion_tokens_details":{"reasoning_tokens":4000}}})

    class Game:
        allowed_keys=()
        action_capabilities=CAPS
        def observe(self):
            return frame()
        def act(self,action):
            assert action.to_dict()==CLICK
            return Outcome(1,True)
        def close(self):
            pass

    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    thread=Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:
        root=tmp_path/"profile"
        main(["--profile",str(root),"model-register","--endpoint",f"http://127.0.0.1:{server.server_port}/v1",
              "--model","test","--structured-json-mode","auto","--max-tokens","1000",
              "--reasoning-effort","off","--deadline","5","--retries","2"])
        profile=Profile(root)
        model=configured_model(profile,Namespace(endpoint=None,model=None),max_calls=3)
        result=run_episode(Game(),profile,model,"test",max_steps=1,learn=True)
        assert result.terminal and result.reward==1 and result.http_requests==3
        assert model.structured_fallbacks==1 and model.token_retries==1
        assert [p["max_tokens"] for p in payloads]==[1000,1000,8192]
        assert all(p["chat_template_kwargs"]=={"enable_thinking":False} for p in payloads)
        report=analyze_session(profile.root,result.session)
        assert report["model_telemetry"]["reasoning_tokens"]==5000
        assert report["model_telemetry"]["structured_fallbacks"]==1
        text=(profile.root/"sessions"/result.session/"events.jsonl").read_text()
        assert "private scratchpad" not in text
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_auto_fallback_respects_retry_after(monkeypatch):
    model=OpenAIModel("http://localhost:1234/v1","test",structured_json_mode="auto",deadline=20)
    sleeps=[]
    payloads=mock_responses(monkeypatch,model,[
        HTTPError(model.url,502,"",{"Retry-After":"3"},BytesIO()),completion('{"key":"a"}')])
    monkeypatch.setattr("cvplay.models.time.sleep",sleeps.append)
    assert model.decide(frame(),("a",),[],"test").action.key=="a"
    assert sleeps==[3] and len(payloads)==2


def test_auto_fallback_retry_after_exceeds_deadline(monkeypatch):
    model=OpenAIModel("http://localhost:1234/v1","test",structured_json_mode="auto",deadline=1)
    payloads=mock_responses(monkeypatch,model,[HTTPError(model.url,502,"",{"Retry-After":"3"},BytesIO())])
    with pytest.raises(ModelRequestError,match="retry exceeds deadline"):
        model.decide(frame(),("a",),[],"test")
    assert len(payloads)==1 and model.structured_json_effective


@pytest.mark.parametrize("extra",[
    {"refusal":"private provider text"},
    {"tool_calls":[{"id":"private tool"}]},
    {"function_call":{"name":"private tool"}}])
def test_non_decision_channels_rejected_even_without_finish_reason(monkeypatch,extra):
    model=OpenAIModel("http://localhost:1234/v1","test")
    response=BytesIO(json.dumps({"choices":[{"message":{"content":'{"key":"a"}',**extra}}]}).encode())
    mock_responses(monkeypatch,model,[response])
    with pytest.raises(ModelRequestError,match="cannot be used as a decision") as err:
        model.decide(frame(),("a",),[],"test")
    assert "private" not in str(err.value) and model.calls==1


def test_multiple_completion_choices_fail_closed(monkeypatch):
    model=OpenAIModel("http://localhost:1234/v1","test")
    response=BytesIO(json.dumps({"choices":[{"message":{"content":'{"key":"a"}'}},
                                          {"message":{"content":'{"key":"b"}'}}]}).encode())
    mock_responses(monkeypatch,model,[response])
    with pytest.raises(ModelRequestError,match="Invalid model completion envelope"):
        model.decide(frame(),("a","b"),[],"test")


@pytest.mark.parametrize("caps",[
    CAPS,ActionCapabilities(("a",),("hold",)),ActionCapabilities(("a","b"),("chord",)),
    ActionCapabilities((),("move",)),ActionCapabilities((),("scroll",)),
    ActionCapabilities((),("drag",),("right",))])
def test_prompt_nested_example_is_valid_for_scope(caps):
    prompt=action_system(caps)
    prefix="Illustrative syntax only (not an instruction to execute or assume a cue): "
    example,_=json.JSONDecoder().raw_decode(prompt.split(prefix,1)[1])
    decision=caps.parse_decision(example,frame())
    assert decision.skill.action==decision.action


def test_offline_training_does_not_silently_ignore_model_settings(tmp_path):
    from cvplay.cli import main
    with pytest.raises(SystemExit) as exc:
        main(["--profile",str(tmp_path),"train-demo","--reasoning-effort","low"])
    assert exc.value.code==2
