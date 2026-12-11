import pytest
from cvplay.app_service import Application
from cvplay.core import Skill,Action
from cvplay.models import OpenAIModel
from test_app_service import running,request
from test_app_training import call,wait


def test_synthetic_model_probe_authorization(tmp_path,monkeypatch):
    seen=[]
    def check(model,**kwargs):
        seen.append((model.model,model.max_calls,kwargs))
        return {"vision_probe_passed":True,"requests":3}
    monkeypatch.setattr(OpenAIModel,"check",check)
    with running(tmp_path) as server:
        profile=call(server,"POST","profiles",{"label":"Demo","game":"stages","capabilities":None})
        target={"endpoint":"http://127.0.0.1:8080/v1","model":"test","reasoning_effort":"auto","reasoning_backend":"auto"}
        profile=call(server,"POST","profiles/"+profile["id"]+"/model",{"model":target})
        path="profiles/"+profile["id"]+"/model-check"
        assert request(server,"POST","/api/v1/"+path,{"authorize":False,"model_target":target})[0]==400
        assert request(server,"POST","/api/v1/"+path,{"authorize":True,"model_target":target|{"model":"wrong"}})[0]==400
        assert not seen
        job=call(server,"POST",path,{"authorize":True,"model_target":target})
        result=wait(server,job["id"])
        assert result["state"]=="complete" and result["result"]["vision_probe_passed"]
        assert seen==[("test",5,{"include_timings":True})]


def test_catalog_champion_starts_without_model(tmp_path):
    with running(tmp_path) as server:
        row=call(server,"POST","profiles",{"label":"Demo","game":"stages","capabilities":None})
        _,profile=server.app.profiles.open(row["id"])
        profile.promote([Skill(.5,.5,(220,40,40),0,Action("s"))],1,0)
        job=call(server,"POST","live/start",{"profile":row["id"],"mode":"play","seconds":1,
                                           "window":None,"authorize":True,"catalog":[]})
        report=wait(server,job["id"])
        assert report["state"]=="complete",report
        assert report["result"]["local_actions"]==1 and report["result"]["reasoning_requests"]==0


def test_pointer_only_native_catalog_dashboard(tmp_path,monkeypatch):
    from cvplay import app_live
    monkeypatch.setattr(app_live,"supported",lambda:True)
    monkeypatch.setattr(app_live,"FOCUS_DELAY",0)
    monkeypatch.setattr(app_live,"window_identity",lambda hwnd:(12,34))
    seen=[]
    def native(profile,hwnd,caps,skills,**kwargs):
        seen.append((caps,skills,kwargs))
        return {"actions":1,"local_actions":1,"reasoning_requests":0,"stop":"action budget"}
    monkeypatch.setattr(app_live,"run_native_hybrid",native)
    app=Application(tmp_path,enable_native=True)
    try:
        row=app.profiles.create({"label":"Pointer","game":"windows",
                                 "capabilities":{"keys":[],"extended":["click"],"buttons":["left"]}})
        skill={"schema_version":3,"all":[{"x":.5,"y":.5,"rgb":[1,2,3],"tolerance":0}],
               "action":{"kind":"click","point":[.5,.5],"button":"left"}}
        job=app.live.start({"profile":row["id"],"mode":"play","seconds":1,"window":{"hwnd":"1","tid":12,"pid":34},
                            "authorize":True,"catalog":[skill]})
        import time
        deadline=time.monotonic()+3
        while app.jobs.get(job["id"])["state"]=="running" and time.monotonic()<deadline:
            time.sleep(.02)
        assert app.jobs.get(job["id"])["state"]=="complete"
        caps,skills,kwargs=seen[0]
        assert caps.keys==() and skills[0].action.kind=="click" and kwargs["max_requests"]==0
        assert not kwargs["authorize_model"]
    finally:
        app.close()
