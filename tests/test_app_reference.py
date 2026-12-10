import pytest
from cvplay.app_service import Application
from cvplay import app_reference
from test_app_active import wait

BODY=dict(games=["racing"],episodes=8,steps=12,repetitions=2,evaluation_episodes=4)


def test_reference_optional_runtime_and_http_boundary(tmp_path,monkeypatch):
    from test_app_service import running,request
    monkeypatch.setattr(app_reference,"available",lambda:False)
    with running(tmp_path) as server:
        route="/api/v1/reference-validation"
        assert request(server,"GET",route,auth=False)[0]==401
        assert request(server,"GET",route,headers={"Host":"attacker.example"})[0]==403
        assert request(server,"POST",route,{},headers={"Origin":"http://evil.example"})[0]==403
        assert request(server,"GET",route)[0]==200


def test_reference_managed_phases(tmp_path,monkeypatch):
    torch=pytest.importorskip("torch")
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    from cvplay import extended_reference
    monkeypatch.setattr(extended_reference,"admission",lambda spec,memory_mib=None:{"device":"cpu"})
    app=Application(tmp_path)
    try:
        row=app.api("POST",["reference-validation"],BODY)
        ident=row["id"]
        assert row["state"]=="created"
        assert app.api("GET",["reference-validation"],{})["runs"][0]["id"]==ident
        with pytest.raises(KeyError):
            app.api("GET",["reference-validation","../outside"],{})
        with pytest.raises(ValueError,match="phase"):
            app.api("POST",["reference-validation",ident,"advance"],{"holdout":True})
        with pytest.raises(ValueError,match="authorization"):
            app.api("POST",["reference-validation",ident,"advance"],{"holdout":1})
        job=app.api("POST",["reference-validation",ident,"advance"],{"holdout":False})
        assert not job["cancellable"]
        assert wait(app,job)["state"]=="complete"
        ready=app.api("GET",["reference-validation",ident],{})
        assert ready["state"]=="ready" and not ready["report"]["holdout_evaluated"]
        job=app.api("POST",["reference-validation",ident,"advance"],{"holdout":True})
        assert not job["cancellable"]
        assert wait(app,job)["state"]=="complete"
        result=app.api("GET",["reference-validation",ident],{})
        assert result["state"]=="complete" and not result["promotion"]
        with pytest.raises(ValueError,match="phase"):
            app.api("POST",["reference-validation",ident,"advance"],{"holdout":True})
    finally:
        app.close()
        torch.set_num_threads(previous)


def test_reference_run_limit_lists_all_managed_runs(tmp_path,monkeypatch):
    pytest.importorskip("torch")
    app=Application(tmp_path)
    try:
        monkeypatch.setattr(app_reference,"MAX_RUNS",2)
        ids={app.api("POST",["reference-validation"],BODY)["id"] for _ in range(2)}
        assert {r["id"] for r in app.api("GET",["reference-validation"],{})["runs"]}==ids
        with pytest.raises(ValueError,match="limit"):
            app.api("POST",["reference-validation"],BODY)
    finally:
        app.close()


def test_interrupted_reference_holdout_is_not_retryable(tmp_path):
    from contextlib import closing
    pytest.importorskip("torch")
    app=Application(tmp_path)
    try:
        row=app.api("POST",["reference-validation"],BODY)
        ident=row["id"]
        path=app.reference._path(ident)
        raw,check=app_reference._encode(dict(holdout_evaluated=False,promotion=False,games={}),app_reference.MAX_REPORT)
        with closing(app.reference._connect(path,True)) as db,db:
            db.execute("UPDATE run SET state='running-holdout',artifact=?,report=?,report_checksum=? WHERE id=1",("a"*64,raw,check))
        with pytest.raises(ValueError,match="phase"):
            app.api("POST",["reference-validation",ident,"advance"],{"holdout":True})
    finally:
        app.close()
