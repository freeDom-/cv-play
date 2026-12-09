import time
from contextlib import closing

import pytest
from cvplay.app_service import Application
from cvplay import app_active


def test_optional_dependency_not_required_for_dashboard(tmp_path,monkeypatch):
    monkeypatch.setattr(app_active,"available",lambda:False)
    app=Application(tmp_path)
    try:
        assert app.api("GET",["active-learning"],{})==dict(available=False,runs=[])
        with pytest.raises(ValueError,match="neural"):
            app.api("POST",["active-learning"],dict(games=["stages"],horizons=[2,3],episodes=2,updates=1,seed=7))
        assert app.api("GET",["status"],{})["local_only"]
    finally:
        app.close()


@pytest.fixture
def neural(monkeypatch):
    torch=pytest.importorskip("torch")
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    from cvplay import active_run
    monkeypatch.setattr(active_run.resources,"discover",lambda **kw:
                        dict(cpu_slots=4,available_mib=4096,cuda_probed=False,cuda=None))
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def wait(app,job):
    end=time.monotonic()+60
    while time.monotonic()<end:
        row=app.jobs.get(job["id"])
        if row["state"]!="running":
            return row
        time.sleep(.02)
    pytest.fail("Active job did not finish")


def test_active_managed_training_and_holdout(tmp_path,neural):
    app=Application(tmp_path)
    try:
        body=dict(games=["stages"],horizons=[2,3],episodes=2,updates=1,seed=7)
        with pytest.raises(ValueError,match="budget"):
            app.api("POST",["active-learning"],body|{"episodes":9})
        row=app.api("POST",["active-learning"],body)
        ident=row["id"]
        assert row["state"]=="created"
        assert app.api("GET",["active-learning"],{})["runs"][0]["id"]==ident
        with pytest.raises(KeyError):
            app.api("GET",["active-learning","../outside"],{})
        with pytest.raises(ValueError,match="phase"):
            app.api("POST",["active-learning",ident,"advance"],{"holdout":True})
        with pytest.raises(ValueError,match="authorization"):
            app.api("POST",["active-learning",ident,"advance"],{"holdout":1})
        job=app.api("POST",["active-learning",ident,"advance"],{"holdout":False})
        assert job["cancellable"]
        assert wait(app,job)["state"]=="complete"
        ready=app.api("GET",["active-learning",ident],{})
        assert ready["state"]=="ready" and not ready["holdout_evaluated"]
        job=app.api("POST",["active-learning",ident,"advance"],{"holdout":True})
        assert not job["cancellable"]
        assert wait(app,job)["state"]=="complete"
        result=app.api("GET",["active-learning",ident],{})
        assert result["holdout_evaluated"] and not result["promotion"]
    finally:
        app.close()


def test_explicit_recovery_and_cancel_only_current_job(tmp_path,neural,monkeypatch):
    from cvplay import active_run
    app=Application(tmp_path)
    try:
        row=app.api("POST",["active-learning"],dict(games=["stages"],horizons=[2,3],episodes=2,updates=1,seed=7))
        ident=row["id"]
        def controlled(*args,**kwargs):
            kwargs["progress"](game="stages",stage=1,episode=1,total_episodes=4)
            end=time.monotonic()+10
            while not kwargs["cancelled"]() and time.monotonic()<end:
                time.sleep(.01)
            active_run.experiment.cancellation_point(kwargs["cancelled"])
            pytest.fail("Cancellation was not received")
        monkeypatch.setattr(active_run.experiment,"_build_game",controlled)
        job=app.api("POST",["active-learning",ident,"advance"],{"holdout":False})
        app.api("POST",["jobs",job["id"],"cancel"],{})
        assert wait(app,job)["state"]=="cancelled"
        assert app.api("GET",["active-learning",ident],{})["completed"]==0
        run=app.active_learning._run(ident)
        with closing(run.connect(True)) as db,db:
            db.execute("UPDATE run SET state='running-training' WHERE id=1")
        recovered=app.api("POST",["active-learning",ident,"recover"],{})
        assert recovered["state"]=="created"
    finally:
        app.close()


def test_active_http_routes_preserve_local_boundary(tmp_path,monkeypatch):
    from test_app_service import running,request
    monkeypatch.setattr(app_active,"available",lambda:False)
    with running(tmp_path) as server:
        route="/api/v1/active-learning"
        assert request(server,"GET",route,auth=False)[0]==401
        assert request(server,"GET",route,headers={"Host":"attacker.example"})[0]==403
        assert request(server,"POST",route,{},headers={"Origin":"http://evil.example"})[0]==403
        assert request(server,"GET",route)[0]==200
        assert request(server,"GET",route+"/../outside")[0]==404


def test_bad_run_isolated_in_list(tmp_path,neural):
    app=Application(tmp_path)
    try:
        path=app.active_learning.root/("a"*32)
        path.mkdir()
        (path/"active-run.sqlite3").write_bytes(b"not sqlite")
        row=app.api("GET",["active-learning"],{})["runs"][0]
        assert row["state"]=="unavailable"
        assert app.api("GET",["status"],{})["local_only"]
    finally:
        app.close()
