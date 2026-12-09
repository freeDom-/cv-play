from contextlib import closing
import pytest
torch=pytest.importorskip("torch")

from cvplay import active_run
from cvplay.workspace_storage import lease


@pytest.fixture(autouse=True)
def resources(monkeypatch):
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(active_run.resources,"discover",lambda **kw:
                        dict(cpu_slots=4,available_mib=4096,cuda_probed=False,cuda=None))
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def create(root,games=("stages","platformer")):
    return active_run.ActiveRun.create(root,games=games,horizons=(2,3),episodes=2,updates=1,seed=7)


def test_durable_boundaries_and_explicit_holdout(tmp_path):
    run=create(tmp_path/"run")
    with pytest.raises(ValueError,match="phase"):
        run.advance(holdout=True)
    first=run.advance()
    assert first["completed"]==1 and first["state"]=="created"
    run=active_run.ActiveRun(run.root)
    second=run.advance()
    assert second["completed"]==2 and second["state"]=="ready" and second["artifact"]
    final=run.advance(holdout=True)
    assert final["state"]=="complete" and final["holdout_evaluated"] and not final["promotion"]
    with pytest.raises(ValueError,match="phase"):
        run.advance(holdout=True)


def test_cancel_and_explicit_recovery(tmp_path,monkeypatch):
    run=create(tmp_path/"run")
    first=run.advance()
    called=[]
    def cancel(**progress):
        called.append(progress)
    result=run.advance(cancelled=lambda:bool(called),progress=cancel)
    assert result["cancelled"] and result["state"]=="created"
    assert result["games"]==first["games"]
    with closing(run.connect(True)) as db,db:
        db.execute("UPDATE run SET state='running-training' WHERE id=1")
    with lease(run.root):
        with pytest.raises(ValueError,match="in use"):
            run.recover()
    assert run.recover()["completed"]==1
    assert run.advance()["state"]=="ready"


def test_failed_training_and_admission(tmp_path,monkeypatch):
    run=create(tmp_path/"run")
    monkeypatch.setattr(active_run.resources,"discover",lambda **kw:
                        dict(cpu_slots=1,available_mib=512,cuda_probed=False,cuda=None))
    with pytest.raises(ValueError,match="resource|Resource"):
        run.advance()
    assert run.status()["state"]=="created"
    monkeypatch.setattr(active_run.resources,"discover",lambda **kw:
                        dict(cpu_slots=4,available_mib=4096,cuda_probed=False,cuda=None))
    def fail(*a,**kw):
        raise RuntimeError("Injected failure")
    monkeypatch.setattr(active_run.experiment,"_build_game",fail)
    with pytest.raises(RuntimeError,match="Injected"):
        run.advance()
    assert run.status()["state"]=="failed-training"
    assert run.recover()["state"]=="created"


def test_interrupted_holdout_cannot_recover(tmp_path):
    run=create(tmp_path/"run",games=("stages",))
    run.advance()
    with closing(run.connect(True)) as db,db:
        db.execute("UPDATE run SET state='running-holdout' WHERE id=1")
    with pytest.raises(ValueError,match="Only interrupted training"):
        run.recover()
    with pytest.raises(ValueError,match="phase"):
        run.advance(holdout=True)


def test_corrupt_game_report_fails_closed(tmp_path):
    run=create(tmp_path/"run")
    run.advance()
    with closing(run.connect(True)) as db,db:
        db.execute("UPDATE games SET report='{}'")
    with pytest.raises(ValueError,match="checksum"):
        run.status()


def test_cancel_before_claim_and_arbitrary_interrupted_io(tmp_path,monkeypatch):
    run=create(tmp_path/"run")
    before=run.status()
    cancelled=run.advance(cancelled=lambda:True)
    assert cancelled["cancelled"] and run.status()==before
    def io_error(*args,**kwargs):
        raise InterruptedError("Unexpected I/O interruption")
    monkeypatch.setattr(active_run.experiment,"_build_game",io_error)
    with pytest.raises(InterruptedError,match="Unexpected"):
        run.advance()
    assert run.status()["state"]=="failed-training"


def test_corrupt_frozen_artifact_blocks_holdout(tmp_path,monkeypatch):
    run=create(tmp_path/"run",games=("stages",))
    ready=run.advance()
    from cvplay.reasoning_artifacts import ReasoningArtifacts
    store=ReasoningArtifacts(run.root)
    raw=store.load(active_run.experiment.KIND,ready["artifact"])
    raw["games"]["stages"]["initial_sha256"]="0"*64
    bad=store.save(active_run.experiment.KIND,raw)
    with closing(run.connect(True)) as db,db:
        db.execute("UPDATE run SET artifact=? WHERE id=1",(bad,))
    monkeypatch.setattr(active_run.experiment,"evaluate",lambda *a:pytest.fail("Premature holdout"))
    with pytest.raises(ValueError,match="artifact differs"):
        run.advance(holdout=True)
    assert run.status()["state"]=="failed-holdout"
