import json
import runpy
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from threading import Thread

import pytest
from cvplay.models import OpenAIModel

QUALIFY=runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts"/"qualify_endpoint.py"))["qualify"]


def test_endpoint_qualification_requires_authorization():
    model=OpenAIModel("http://127.0.0.1:1/v1","test",timeout=8,deadline=10,retries=0,max_calls=18)
    with pytest.raises(ValueError,match="authorization"):
        QUALIFY(model)
    assert model.calls==0


@pytest.mark.parametrize("auth_failed",[False,True])
def test_synthetic_gateway_end_to_end(auth_failed):
    requests=[]
    replies=iter([{"color":"red"},{"color":"blue"},{"key":"left"},{"key":"right"},
                  {"action":{"kind":"click","button":"left","point":[.5,.5]}},
                  {"action":{"kind":"click","button":"left","point":[.5,.5]}},{"action":None}])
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
        def do_GET(self):
            requests.append(("GET",self.path,None,self.headers.get("Authorization")))
            self.respond(401 if auth_failed else 200,{"data":[{"id":"private-model"}]})
        def do_POST(self):
            payload=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(("POST",self.path,payload,self.headers.get("Authorization")))
            self.respond(200,{"choices":[{"finish_reason":"stop",
                "message":{"content":json.dumps(next(replies)),"reasoning_content":"private scratchpad"}}]})

    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    thread=Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:
        model=OpenAIModel(f"http://127.0.0.1:{server.server_port}/v1","private-model","private-key",
            timeout=8,deadline=10,retries=0,max_calls=18,reasoning_effort="low",reasoning_backend="reasoning_effort")
        result=QUALIFY(model,authorize=True)
        assert result["passed"] is not auth_failed
        assert result["physical_requests"]==(1 if auth_failed else 9)
        assert all(r[3]=="Bearer private-key" for r in requests)
        assert all(r[1]=="/v1/models" and r[2] is None for r in requests if r[0]=="GET")
        if not auth_failed:
            assert len(result["checks"])==7 and all(result["checks"].values())
            posts=[r[2] for r in requests if r[0]=="POST"]
            assert len(posts)==7 and all(p["reasoning_effort"]=="low" for p in posts)
            for p in posts:
                assert p["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
            for p in posts[-3:]:
                context=json.loads(p["messages"][1]["content"][0]["text"])
                assert context["authorized_keys"]==[]
                assert context["action_capabilities"]["extended"]==["click"]
        else:
            assert result["failure"]["stage"]=="discovery"
            assert result["failure"]["diagnostic"]=="Model request failed (HTTP 401)"
        serialized=json.dumps(result)
        assert all(s not in serialized for s in ("private-key","private-model","private scratchpad","127.0.0.1"))
        assert result["synthetic_only"] and not result["native_input"] and not result["game_delivery_verified"]
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
