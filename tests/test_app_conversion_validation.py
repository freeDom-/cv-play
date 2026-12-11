import pytest
from cvplay.app_service import Application
from cvplay import app_conversion_validation
from test_app_active import wait

BODY=dict(games=["platformer"],episodes=2,steps=4,updates=1,repetitions=2)


def test_optional_runtime_and_http_authorization(tmp_path,monkeypatch):
    from test_app_service import running,request
    monkeypatch.setattr(app_conversion_validation,"available",lambda:False)
    with running(tmp_path) as server:
        route="/api/v1/conversion-validation"
        assert request(server,"GET",route,auth=False)[0]==401
        assert request(server,"GET",route,headers={"Host":"attacker.example"})[0]==403
        assert request(server,"POST",route,{},headers={"Origin":"http://evil.example"})[0]==403
        assert request(server,"GET",route)[0]==200


def test_conversion_validation_managed_phases(tmp_path):
    torch=pytest.importorskip("torch")
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    app=Application(tmp_path)
    try:
        row=app.api("POST",["conversion-validation"],BODY)
        ident=row["id"]
        assert row["state"]=="created"
        assert app.api("GET",["conversion-validation"],{})["runs"][0]["id"]==ident
        with pytest.raises(KeyError):
            app.api("GET",["conversion-validation","../outside"],{})
        with pytest.raises(ValueError,match="phase"):
            app.api("POST",["conversion-validation",ident,"advance"],{"holdout":True})
        with pytest.raises(ValueError,match="authorization"):
            app.api("POST",["conversion-validation",ident,"advance"],{"holdout":1})
        job=app.api("POST",["conversion-validation",ident,"advance"],{"holdout":False})
        assert not job["cancellable"]
        assert wait(app,job)["state"]=="complete"
        ready=app.api("GET",["conversion-validation",ident],{})
        assert ready["state"]=="ready" and not ready["report"]["holdout_evaluated"]
        job=app.api("POST",["conversion-validation",ident,"advance"],{"holdout":True})
        assert not job["cancellable"]
        assert wait(app,job)["state"]=="complete"
        result=app.api("GET",["conversion-validation",ident],{})
        assert result["state"]=="complete" and result["report"]["holdout_evaluated"]
        assert not result["promotion"]
        with pytest.raises(ValueError,match="phase"):
            app.api("POST",["conversion-validation",ident,"advance"],{"holdout":True})
    finally:
        app.close()
        torch.set_num_threads(previous)
