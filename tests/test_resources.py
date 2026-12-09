import pytest
from cvplay.resources import plan,discover
from cvplay.cli import main
from test_app_service import running,request
import json


def test_resource_plan_limits_and_explicit_device():
    snapshot=dict(cpu_slots=8,available_mib=1024,cuda_probed=False,cuda=None)
    assert plan(snapshot,episodes=8)["workers"]==2
    assert plan(snapshot,episodes=1)["workers"]==1
    assert plan(snapshot,episodes=8,memory_budget_mib=256)["workers"]==1
    with pytest.raises(ValueError):
        plan(snapshot,episodes=8,workers=3)
    with pytest.raises(ValueError,match="CUDA"):
        plan(snapshot,episodes=8,device="cuda")
    assert plan(snapshot|{"cuda_probed":True,"cuda":{"free_mib":1024}},episodes=8,device="cuda")["device"]=="cuda"
    assert plan(snapshot|{"available_mib":None},episodes=8)["workers"]==1
    with pytest.raises(ValueError):
        plan(snapshot|{"available_mib":511},episodes=8)
    with pytest.raises(ValueError):
        plan(snapshot,episodes=True)


def test_cli_and_dashboard_resource_snapshot(tmp_path,capsys,monkeypatch):
    monkeypatch.setattr("cvplay.resources.discover",lambda **kwargs:dict(cpu_slots=4,available_mib=2048,cuda_probed=False,cuda=None))
    main(["resource-plan","--episodes","1"])
    assert json.loads(capsys.readouterr().out)["plan"]["workers"]==1
    with running(tmp_path) as server:
        status,body,_=request(server,"GET","/api/v1/resources")
        assert status==200
        data=json.loads(body)
        assert data["cpu_slots"]>=1 and not data["cuda_probed"]
        assert data["cuda"] is None


def test_auto_worker_cli_preserves_json_stdout(tmp_path,monkeypatch,capsys):
    monkeypatch.setattr("cvplay.resources.discover",lambda **kwargs:dict(cpu_slots=2,available_mib=1024,cuda_probed=False,cuda=None))
    called=[]
    monkeypatch.setattr("cvplay.parallel.collect_parallel",lambda root,**kw:called.append(kw) or {"ok":True})
    main(["--profile",str(tmp_path/"out"),"parallel-collect","--workers","auto","--episodes","2"])
    assert called[0]["workers"]==1
    captured=capsys.readouterr()
    assert json.loads(captured.out)=={"ok":True}
    assert json.loads(captured.err)["resource_plan"]["workers"]==1
