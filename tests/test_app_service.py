from contextlib import contextmanager
import http.client
import json
import threading
import time

import pytest
from cvplay.app_service import Application,Server,JobQueue,Busy


@contextmanager
def running(tmp_path):
    app=Application(tmp_path)
    with Server(app) as server:
        thread=threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()
            app.close()


def request(server,method,path,body=None,headers=None,auth=True):
    # The local handler can legitimately wait up to ten seconds on SQLite,
    # plus filesystem work on loaded Windows runners. Keep the client bounded
    # but do not time out before the server can report its actual result.
    # Dedicated socket/body deadline tests retain their own short timeouts.
    connection=http.client.HTTPConnection("127.0.0.1",server.server_port,timeout=20)
    options={"Authorization":"Bearer "+server.token} if auth else {}
    if body is not None:
        options.update({"Content-Type":"application/json","Origin":server.origin})
        body=json.dumps(body)
    options.update(headers or {})
    try:
        connection.request(method,path,body=body,headers=options)
        response=connection.getresponse()
        data=response.read()
        return response.status,data,response.headers
    finally:
        connection.close()


def test_http_boundary(tmp_path):
    with running(tmp_path) as server:
        status,body,headers=request(server,"GET","/",auth=False)
        assert status==200 and b"cv-play" in body
        assert headers["X-Frame-Options"]=="DENY"
        assert request(server,"GET","/api/v1/status",auth=False)[0]==401
        assert request(server,"GET","/api/v1/status",headers={"Host":"attacker.example"})[0]==403
        assert request(server,"GET","/api/v1/status",headers={"Origin":"http://evil.example"})[0]==403
        status,body,_=request(server,"GET","/api/v1/status")
        assert status==200 and json.loads(body)["api_version"]==1
        assert request(server,"POST","/api/v1/diagnostics/capture",{"frames":1,"interval_ms":10},
                       headers={"Origin":"null"})[0]==403
        assert request(server,"GET","/api/v1/../status")[0]==404
        assert request(server,"GET","/api/v1/status?token=secret")[0]==404


def test_job_and_diagnostics(tmp_path):
    with running(tmp_path) as server:
        code,data,_=request(server,"POST","/api/v1/diagnostics/capture",{"frames":2,"interval_ms":10})
        assert code==200
        ident=json.loads(data)["id"]
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            code,data,_=request(server,"GET","/api/v1/jobs/"+ident)
            result=json.loads(data)
            if result["state"]!="running":
                break
            time.sleep(.02)
        assert result["state"]=="complete" and result["result"]["captures"]==2
        assert request(server,"POST","/api/v1/jobs/"+ident+"/cancel",{})[0]==409
        assert request(server,"POST","/api/v1/diagnostics/capture",{"frames":1000,"interval_ms":10})[0]==400


def test_single_job_and_cooperative_stop():
    queue=JobQueue()
    entered=threading.Event()
    def task(stop,progress):
        entered.set()
        stop.wait(3)
        return {"stopped":stop.is_set()}
    row=queue.start("test",task)
    assert entered.wait(1)
    with pytest.raises(Busy):
        queue.start("other",task)
    queue.cancel(row["id"])
    queue.close()
    assert queue.get(row["id"])["state"]=="cancelled"
    assert queue.get(row["id"])["result"]["stopped"]


def test_duplicate_fields_and_get_body(tmp_path):
    with running(tmp_path) as server:
        conn=http.client.HTTPConnection("127.0.0.1",server.server_port,timeout=5)
        conn.request("POST","/api/v1/diagnostics/capture",
                     body='{"frames":1,"frames":2,"interval_ms":10}',
                     headers={"Authorization":"Bearer "+server.token,"Origin":server.origin,
                              "Content-Type":"application/json"})
        response=conn.getresponse()
        assert response.status==400
        response.read()
        conn.close()
        assert request(server,"GET","/api/v1/status",{})[0]==400
        assert not server.app.jobs.list()


@pytest.mark.parametrize("method,path,headers,auth,expected",[
    ("POST","/api/v1/diagnostics/capture",{"Origin":"null"},True,403),
    ("POST","/api/v1/diagnostics/capture",{"Host":"attacker.example"},True,403),
    ("POST","/api/v1/diagnostics/capture",{},False,401),
    ("POST","/api/v1/not-found?query=1",{},True,404),
    ("POST","/api/v1/diagnostics/capture",{"Content-Type":"text/plain"},True,415),
    ("GET","/api/v1/status",{},True,400),
])
def test_rejected_framed_body_delivers_status(tmp_path,method,path,headers,auth,expected):
    with running(tmp_path) as server:
        for _ in range(3):
            code,data,_=request(server,method,path,{"frames":1,"interval_ms":10},
                                headers=headers,auth=auth)
            assert code==expected and "error" in json.loads(data)
        assert not server.app.jobs.list()
        assert request(server,"GET","/api/v1/status")[0]==200


def test_rejection_does_not_wait_for_body_before_reply(tmp_path):
    with running(tmp_path) as server:
        conn=http.client.HTTPConnection("127.0.0.1",server.server_port,timeout=2)
        try:
            conn.putrequest("POST","/api/v1/diagnostics/capture")
            conn.putheader("Origin","null")
            conn.putheader("Content-Length","100")
            conn.endheaders()
            response=conn.getresponse()
            assert response.status==403
            assert "error" in json.loads(response.read())
        finally:
            conn.close()
        assert not server.app.jobs.list()


@pytest.mark.parametrize("headers",[
    {"Content-Length":"32769"},
    {"Content-Length":"100","Expect":"100-continue"},
    {"Content-Length":"100","Transfer-Encoding":"chunked"},
])
def test_rejection_does_not_drain_unsafe_framing(tmp_path,headers):
    with running(tmp_path) as server:
        conn=http.client.HTTPConnection("127.0.0.1",server.server_port,timeout=2)
        try:
            conn.putrequest("POST","/api/v1/diagnostics/capture")
            conn.putheader("Origin","null")
            for key,value in headers.items():
                conn.putheader(key,value)
            conn.endheaders()
            response=conn.getresponse()
            assert response.status==403
            assert "error" in json.loads(response.read())
        finally:
            conn.close()
        assert not server.app.jobs.list()
