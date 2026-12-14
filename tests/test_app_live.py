from PIL import Image
from cvplay.core import Observation
from cvplay.app_service import Application
from test_app_service import running,request
from test_app_training import call,wait


def test_offline_preview_and_native_disabled(tmp_path):
    with running(tmp_path) as server:
        profile=call(server,"POST","profiles",{"label":"Demo","game":"stages","capabilities":None})
        body={"profile":profile["id"],"mode":"preview","seconds":1,"window":None,"authorize":True,"catalog":[]}
        assert request(server,"POST","/api/v1/live/start",body|{"authorize":False})[0]==400
        job=call(server,"POST","live/start",body)
        row=wait(server,job["id"])
        assert row["state"]=="complete",row
        assert row["result"]["actions"]==0 and row["progress"]["preview_jpeg"]
        assert request(server,"GET","/api/v1/live/windows")[0]==400
        native=call(server,"POST","profiles",{"label":"Windows","game":"windows","capabilities":{"keys":["a"],"extended":[],"buttons":[]}})
        assert request(server,"POST","/api/v1/live/start",body|{"profile":native["id"]})[0]==400


def test_native_session_explicit_identity_and_stop(tmp_path,monkeypatch):
    from cvplay import app_live
    import threading
    entered=threading.Event()
    calls=[]
    monkeypatch.setattr(app_live,"supported",lambda:True)
    monkeypatch.setattr(app_live,"FOCUS_DELAY",0)
    monkeypatch.setattr(app_live,"window_identity",lambda hwnd:(12,34))
    monkeypatch.setattr(app_live,"list_windows",lambda:[(5,"Mock Game")])
    def native(profile,hwnd,caps,skills,**kwargs):
        calls.append(kwargs)
        kwargs["preview"](Observation.from_image(Image.new("RGB",(32,32),"red")),0)
        entered.set()
        assert kwargs["stop_event"].wait(5)
        return {"actions":0,"stop":"cancelled"}
    monkeypatch.setattr(app_live,"run_native_hybrid",native)
    app=Application(tmp_path,enable_native=True)
    try:
        p=app.profiles.create({"label":"Windows","game":"windows","capabilities":{"keys":["a"],"extended":[],"buttons":[]}})
        body={"profile":p["id"],"mode":"preview","seconds":5,"window":{"hwnd":"5","tid":12,"pid":34},"authorize":True,"catalog":[]}
        assert app.live.windows()[0]["hwnd"]=="5"
        job=app.live.start(body)
        assert entered.wait(5)
        app.jobs.cancel(job["id"])
        app.jobs.close()
        assert app.jobs.get(job["id"])["state"]=="cancelled"
        assert calls[0]["expected_identity"]==(12,34) and calls[0]["preview_only"]
        assert calls[0]["max_requests"]==0
    finally:
        app.close()


def test_preview_discards_stale_frame():
    import time
    from dataclasses import replace
    from cvplay.app_live import Preview
    updates=[]
    preview=Preview(lambda **row:updates.append(row))
    obs=Observation.from_image(Image.new("RGB",(32,32),"red"))
    preview(replace(obs,captured_at=time.monotonic()-2),0)
    assert not updates
    preview(obs,0)
    assert len(updates)==1
    assert updates[0]["sequence"]==1


def test_native_window_identity_mismatch(tmp_path,monkeypatch):
    import pytest
    from cvplay import app_live
    monkeypatch.setattr(app_live,"supported",lambda:True)
    monkeypatch.setattr(app_live,"window_identity",lambda hwnd:(12,99))
    app=Application(tmp_path,enable_native=True)
    try:
        p=app.profiles.create({"label":"Windows","game":"windows","capabilities":{"keys":["a"],"extended":[],"buttons":[]}})
        with pytest.raises(ValueError,match="identity"):
            app.live.start({"profile":p["id"],"mode":"preview","seconds":5,"window":{"hwnd":"5","tid":12,"pid":34},"authorize":True,"catalog":[]})
        assert not app.jobs.list()
    finally:
        app.close()


def test_offline_visual_exploration_requires_authorization(tmp_path):
    with running(tmp_path) as server:
        profile=call(server,"POST","profiles",{"label":"Demo","game":"stages","capabilities":None})
        body={"profile":profile["id"],"mode":"explore","seconds":1,"window":None,"authorize":True,"catalog":[]}
        assert request(server,"POST","/api/v1/live/start",body|{"authorize":False})[0]==400
        job=call(server,"POST","live/start",body)
        row=wait(server,job["id"])
        assert row["state"]=="complete",row
        assert row["result"]["actions"]>0 and row["result"]["reasoning_requests"]==0
        assert not row["result"]["exploration"]["promotion"]


def test_continuous_offline_dashboard_scope(tmp_path):
    with running(tmp_path) as server:
        profile=call(server,"POST","profiles",{"label":"Demo","game":"stages","capabilities":None})
        body={"profile":profile["id"],"mode":"continuous","seconds":2,"window":None,
              "authorize":True,"catalog":[],"episodes":2,"actions":4}
        assert request(server,"POST","/api/v1/live/start",body|{"authorize":False})[0]==400
        assert request(server,"POST","/api/v1/live/start",body|{"episodes":9})[0]==400
        job=call(server,"POST","live/start",body)
        row=wait(server,job["id"])
        assert row["state"]=="complete",row
        assert row["result"]["actions"]<=4 and len(row["result"]["episodes"])<=2
        assert not row["result"]["native_desktop"] and not row["result"]["automatic_promotion"]
        native=call(server,"POST","profiles",{"label":"Windows","game":"windows",
                     "capabilities":{"keys":["a"],"extended":[],"buttons":[]}})
        assert request(server,"POST","/api/v1/live/start",body|{"profile":native["id"]})[0]==400


def test_catalog_preflight_and_local_only(tmp_path):
    with running(tmp_path) as server:
        profile=call(server,"POST","profiles",{"label":"Demo","game":"stages","capabilities":None})
        body={"profile":profile["id"],"mode":"play","seconds":1,"window":None,"authorize":True,"catalog":[]}
        status,error,_=request(server,"POST","/api/v1/live/start",body)
        assert status==400
        assert "No reviewed catalog or champion" in str(error)
        skill={"x":0.5,"y":0.5,"rgb":[1,2,3],"tolerance":0,"key":"s"}
        job=call(server,"POST","live/start",body|{"catalog":[skill]})
        row=wait(server,job["id"])
        assert row["state"]=="complete",row
        assert row["result"]["actions"]==0 and row["result"]["reasoning_requests"]==0
        assert "No catalog action" in row["result"]["diagnostic"]


def test_native_interruption_classification(tmp_path,monkeypatch):
    import time
    from cvplay import app_live
    from cvplay.hybrid import DispatchInterrupted
    from cvplay.live_diagnostics import record_failure
    from cvplay.storage import Recording
    monkeypatch.setattr(app_live,"supported",lambda:True)
    monkeypatch.setattr(app_live,"FOCUS_DELAY",0)
    monkeypatch.setattr(app_live,"window_identity",lambda hwnd:(12,34))
    app=Application(tmp_path,enable_native=True)
    try:
        p=app.profiles.create({"label":"Windows","game":"windows","capabilities":{"keys":["a"],"extended":[],"buttons":[]}})
        body={"profile":p["id"],"mode":"preview","seconds":1,"window":{"hwnd":"5","tid":12,"pid":34},"authorize":True,"catalog":[]}
        for exc,state in [(DispatchInterrupted("deadline"),"complete"),
                          (DispatchInterrupted("proposal_age"),"failed"),
                          (InterruptedError("F12 stop requested"),"cancelled"),
                          (InterruptedError("private I/O detail"),"failed")]:
            def native(profile,*args,**kwargs):
                try:
                    raise exc
                except InterruptedError as caught:
                    record_failure(Recording(profile.root),caught,stage="dispatch")
                    raise
            monkeypatch.setattr(app_live,"run_native_hybrid",native)
            job=app.live.start(body)
            end=time.monotonic()+5
            while app.jobs.get(job["id"])["state"]=="running" and time.monotonic()<end:
                time.sleep(.01)
            row=app.jobs.get(job["id"])
            assert row["state"]==state,row
            details=row["failure"] if state=="failed" else row["result"]
            assert details["http_requests"]==0 and not details["recording_complete"]
            assert "private I/O detail" not in str(details)
    finally:
        app.close()
