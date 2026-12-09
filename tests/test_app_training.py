import json
import time
from test_app_service import running,request
from cvplay.app_service import Application


def call(server,method,path,body=None):
    status,data,_=request(server,method,"/api/v1/"+path,body)
    assert status==200,(status,data)
    return json.loads(data)


def wait(server,ident):
    deadline=time.monotonic()+15
    while time.monotonic()<deadline:
        row=call(server,"GET","jobs/"+ident)
        if row["state"]!="running":
            return row
        time.sleep(.025)
    raise AssertionError("Job did not finish")


def test_dashboard_durable_training(tmp_path):
    with running(tmp_path) as server:
        profile=call(server,"POST","profiles",{"label":"Demo","game":"stages","capabilities":None})
        base="profiles/"+profile["id"]+"/training"
        spec={"iterations":2,"episodes":2,"max_steps":12,"explorer":"adaptive","autonomous":False}
        row=call(server,"POST",base,spec)
        assert call(server,"POST",base+"/"+row["id"]+"/pause",{})["state"]=="paused"
        task=call(server,"POST",base+"/"+row["id"]+"/start",{})
        result=wait(server,task["id"])
        assert result["state"]=="complete",result
        final=call(server,"GET",base+"/"+row["id"])
        assert final["completed"]==2 and final["state"]=="complete"
        assert request(server,"POST","/api/v1/"+base,spec|{"iterations":11})[0]==400
    app=Application(tmp_path)
    try:
        assert app.training.get(profile["id"],row["id"])["completed"]==2
    finally:
        app.close()


def test_learning_phases_and_holdout_authorization(tmp_path):
    with running(tmp_path) as server:
        row=call(server,"POST","learning",{"algorithm":"relative","episodes":8,"seed":0,"device":"cpu"})
        path="learning/"+row["id"]
        assert request(server,"POST","/api/v1/"+path+"/advance",{"holdout":True})[0]==400
        job=call(server,"POST",path+"/advance",{"holdout":False})
        assert job["cancellable"] is False
        assert wait(server,job["id"])["state"]=="complete"
        assert call(server,"GET",path)["state"]=="trained"
        assert request(server,"POST","/api/v1/learning",{"algorithm":"dqn","episodes":8,"seed":0,"device":"cuda"})[0]==400


def test_read_only_training_list_and_pause_running_iteration(tmp_path,monkeypatch):
    import threading
    entered=threading.Event()
    release=threading.Event()
    def train(*args,**kwargs):
        entered.set()
        assert release.wait(5)
        return {"training_seeds":[0]}
    monkeypatch.setattr("cvplay.training.train_iteration",train)
    with running(tmp_path) as server:
        profile=call(server,"POST","profiles",{"label":"Demo","game":"stages","capabilities":None})
        base="profiles/"+profile["id"]+"/training"
        path=server.app.profiles._path(profile["id"])
        assert call(server,"GET",base)==[]
        assert not (path/"training.sqlite3").exists()
        row=call(server,"POST",base,{"iterations":2,"episodes":2,"max_steps":12,"explorer":"adaptive","autonomous":False})
        job=call(server,"POST",base+"/"+row["id"]+"/start",{})
        try:
            assert entered.wait(5)
            state=call(server,"POST",base+"/"+row["id"]+"/pause",{})
            assert state["request"]=="pause" and state["state"]=="running"
        finally:
            release.set()
        assert wait(server,job["id"])["state"]=="complete"
        state=call(server,"GET",base+"/"+row["id"])
        assert state["state"]=="paused" and state["completed"]==1
