"""Native menu regressions on the isolated Xvfb display and loopback HTTP."""
import base64
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from io import BytesIO
import json
import os
import sys
import threading
import time

import pytest
from PIL import Image

from native_x11_game_fixture import fixture,MENU_COLORS,MENU_POINTS
from test_app_native_x11 import native_server,create_profile
from test_app_service import request
from test_app_training import call,wait

pytestmark=pytest.mark.skipif(sys.platform!="linux" or os.environ.get("CVPLAY_X11_TEST")!="1",
                              reason="requires explicitly selected disposable Xvfb display")


@contextmanager
def gateway(mode="normal"):
    requests=[]
    entered=threading.Event()
    release=threading.Event()
    finished=threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def do_POST(self):
            try:
                assert self.path=="/v1/chat/completions"
                size=int(self.headers["Content-Length"])
                assert 0<size<=16*1024*1024
                body=json.loads(self.rfile.read(size))
                parts=body["messages"][-1]["content"]
                context=json.loads(parts[0]["text"])
                url=parts[1]["image_url"]["url"]
                assert url.startswith("data:image/png;base64,")
                with Image.open(BytesIO(base64.b64decode(url.split(",",1)[1],validate=True))) as image:
                    color=image.convert("RGB").getpixel((0,0))
                    stage=MENU_COLORS.index(int.from_bytes(bytes(color),"big"))
                requests.append(dict(stage=stage,context=context,structured="response_format" in body))
                entered.set()
                if mode in ("blocked","timeout"):
                    release.wait(8 if mode=="timeout" else 5)
                if mode=="fallback" and "response_format" in body:
                    self.send_response(502)
                    self.end_headers()
                    return
                if mode=="http":
                    self.send_response(503)
                    self.end_headers()
                    return
                point=MENU_POINTS[stage] if stage<3 else None
                action=(dict(kind="click",button="left",point=[point[0]/319,point[1]/239])
                        if point is not None else None)
                content=("not JSON" if mode=="invalid" else
                         json.dumps(dict(action=action,hypothesis="",skill=None)))
                envelope=dict(choices=[dict(message=dict(content=content),finish_reason="stop")],
                              usage=dict(completion_tokens=20))
                data=json.dumps(envelope).encode()
                self.send_response(200)
                self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError):
                pass
            finally:
                finished.set()

    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1",requests,entered,release,finished
    finally:
        release.set()
        server.shutdown()
        thread.join()
        server.server_close()


def model_body(server,game,endpoint,*,effort="off",seconds=10,max_requests=4):
    profile=create_profile(server,keys=(),extended=("click",),buttons=("left",))
    configured=call(server,"POST","profiles/"+profile["id"]+"/model",{"model":{
        "endpoint":endpoint,"model":"scripted-menu","reasoning_effort":effort,"reasoning_backend":"auto"}})
    row=next(row for row in call(server,"GET","live/targets/linux-x11") if row["xid"]==str(game.window))
    target={key:row[key] for key in ("xid","pid","process_start_ticks")}
    return dict(profile=profile["id"],mode="model",seconds=seconds,window=target,
                authorize=True,catalog=[],authorize_model=True,max_requests=max_requests,
                model_target=configured["model"],model_intent="menu")


@pytest.fixture(autouse=True)
def isolated_test_options(monkeypatch):
    from cvplay import app_live
    monkeypatch.setattr(app_live,"FOCUS_DELAY",0)
    monkeypatch.delenv("CV_PLAY_API_KEY",raising=False)


@pytest.mark.parametrize("effort",["off","low"])
def test_three_native_menu_decisions_then_abstention(tmp_path,effort):
    exercise_menu(tmp_path,effort)


def exercise_menu(tmp_path,effort,*,managed=False):
    with fixture("menu",managed=managed) as game,gateway() as (endpoint,requests,_,_,_),native_server(tmp_path) as server:
        assert (game.frame is not None)==managed
        body=model_body(server,game,endpoint,effort=effort)
        assert request(server,"POST","/api/v1/live/start",body|{"authorize_model":False})[0]==400
        assert not requests
        row=wait(server,call(server,"POST","live/start",body)["id"])
        assert row["state"]=="complete",row
        result=row["result"]
        if managed:
            assert result["capture"]["frame_xid"]==str(game.frame),row
        assert result["reasoning_actions"]==3 and result["http_requests"]==4
        assert result["stop"]=="model abstained" and result["model_abstentions"]==1
        assert result["reward"] is None and not result["native_delivery_verified"]
        assert [r["stage"] for r in requests]==[0,1,2,3]
        assert [len(r["context"]["recent_evidence"]) for r in requests]==[0,1,2,3]
        assert all(r["context"]["authorized_keys"]==[] for r in requests)
        received=game.snapshot()
        assert received["stage"]==3 and len(received["received"])==3
        assert all(event[0:2]==("button",1) for event in received["received"])


@pytest.mark.parametrize("mode,kind",[("invalid","invalid_json"),("http","http")])
def test_native_gateway_error_never_dispatches(tmp_path,mode,kind):
    with fixture("menu") as game,gateway(mode) as (endpoint,requests,_,_,_),native_server(tmp_path) as server:
        row=wait(server,call(server,"POST","live/start",model_body(server,game,endpoint))["id"])
        assert row["state"]=="failed",row
        assert row["failure"]["model_error_kind"]==kind
        assert row["failure"]["http_requests"]==1
        assert not game.snapshot()["received"]
        assert requests


def test_native_model_stale_response_is_discarded(tmp_path):
    with fixture("menu") as game,gateway("blocked") as (endpoint,requests,entered,release,_),native_server(tmp_path) as server:
        body=model_body(server,game,endpoint,max_requests=1)
        job=call(server,"POST","live/start",body)
        assert entered.wait(5)
        game.command("advance")
        release.set()
        row=wait(server,job["id"])
        assert row["state"]=="complete",row
        result=row["result"]
        assert result["actions"]==0 and result["stale_skips"]>=1
        assert result["stop"]=="reasoning budget"
        assert not game.snapshot()["received"]


def test_native_model_cancelled_response_is_discarded(tmp_path):
    with fixture("menu") as game,gateway("blocked") as (endpoint,_,entered,release,finished),native_server(tmp_path) as server:
        job=call(server,"POST","live/start",model_body(server,game,endpoint))
        assert entered.wait(5)
        call(server,"POST","jobs/"+job["id"]+"/cancel",{})
        row=wait(server,job["id"])
        assert row["state"]=="cancelled",row
        release.set()
        assert finished.wait(5)
        assert not game.snapshot()["received"]


def test_physical_retry_budget_is_not_false_menu_abstention(tmp_path):
    from cvplay.storage import Profile
    with fixture("menu") as game,gateway("fallback") as (endpoint,requests,_,_,_),native_server(tmp_path) as server:
        body=model_body(server,game,endpoint,max_requests=2)
        profile=Profile(tmp_path/"profiles"/body["profile"])
        config=profile.setting("model_config")
        profile.set_setting("model_config",config|{"structured_json_mode":"auto","structured_json":True})
        row=wait(server,call(server,"POST","live/start",body)["id"])
        assert row["state"]=="complete",row
        result=row["result"]
        assert result["reasoning_actions"]==1 and result["http_requests"]==2
        assert result["reasoning_requests"]==1 and result["model_abstentions"]==0
        assert result["stop"]=="reasoning budget"
        assert [r["structured"] for r in requests]==[True,False]
        assert game.snapshot()["stage"]==1


def test_native_gateway_timeout_does_not_dispatch(tmp_path):
    with fixture("menu") as game,gateway("timeout") as (endpoint,_,_,_,_),native_server(tmp_path) as server:
        body=model_body(server,game,endpoint,seconds=10)
        body["reasoning_options"]={"timeout":5,"revalidation":"exact"}
        row=wait(server,call(server,"POST","live/start",body)["id"])
        assert row["state"]=="failed",row
        assert row["failure"]["model_error_kind"]=="timeout"
        assert row["failure"]["http_requests"]==1
        assert not game.snapshot()["received"]
