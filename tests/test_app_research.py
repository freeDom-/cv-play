from contextlib import closing
import pytest
from cvplay.app_service import Application
from cvplay import app_research
from test_app_active import wait


BODY=dict(game="stages",algorithm="double",checkpoints=[2],steps=4,
          updates=1,repetitions=2,evaluation_episodes=4,seed=7)


def test_optional_research_runtime(tmp_path,monkeypatch):
    monkeypatch.setattr(app_research,"available",lambda:False)
    app=Application(tmp_path)
    try:
        assert app.api("GET",["research"],{})==dict(available=False,runs=[])
        with pytest.raises(ValueError,match="neural"):
            app.api("POST",["research"],BODY)
    finally:
        app.close()


def test_research_api(tmp_path,monkeypatch):
    torch=pytest.importorskip("torch")
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    from cvplay import research_run
    monkeypatch.setattr(research_run,"admission",lambda spec,memory_mib=None:{"device":"cpu"})
    app=Application(tmp_path)
    try:
        with pytest.raises(ValueError,match="budget"):
            app.api("POST",["research"],BODY|{"checkpoints":[257]})
        row=app.api("POST",["research"],BODY)
        ident=row["id"]
        assert row["state"]=="created"
        with pytest.raises(KeyError):
            app.api("GET",["research","../outside"],{})
        with pytest.raises(ValueError,match="authorization"):
            app.api("POST",["research",ident,"advance"],{"holdout":True,"all":True})
        job=app.api("POST",["research",ident,"advance"],{"holdout":False,"all":True})
        assert job["cancellable"]
        assert wait(app,job)["state"]=="complete"
        ready=app.api("GET",["research",ident],{})
        assert ready["state"]=="ready" and ready["completed"]==2
        assert "results" not in ready["repetitions"][0]["stages"][0]["development"]
        job=app.api("POST",["research",ident,"advance"],{"holdout":True,"all":False})
        assert not job["cancellable"]
        assert wait(app,job)["state"]=="complete"
        result=app.api("GET",["research",ident],{})
        assert result["holdout_evaluated"] and not result["promotion"]
        assert len(result["aggregate"])==1
    finally:
        app.close()
        torch.set_num_threads(previous)


def test_research_http_boundary(tmp_path,monkeypatch):
    from test_app_service import running,request
    monkeypatch.setattr(app_research,"available",lambda:False)
    with running(tmp_path) as server:
        route="/api/v1/research"
        assert request(server,"GET",route,auth=False)[0]==401
        assert request(server,"GET",route,headers={"Host":"attacker.example"})[0]==403
        assert request(server,"POST",route,{},headers={"Origin":"http://evil.example"})[0]==403
        assert request(server,"GET",route)[0]==200


def test_research_cli_create_and_status(tmp_path,capsys):
    pytest.importorskip("torch")
    import json
    from cvplay.cli import main
    path=str(tmp_path/"cli")
    main(["--profile",path,"research-create","--game","stages","--algorithm","double",
          "--checkpoints","2","--steps","4","--updates","1","--repetitions","1",
          "--evaluation-episodes","4"])
    assert json.loads(capsys.readouterr().out)["state"]=="created"
    main(["--profile",path,"research-status"])
    assert json.loads(capsys.readouterr().out)["spec"]["checkpoints"]==[2]
