import pytest
torch=pytest.importorskip("torch")

from cvplay.iterative_learning import train_iterative,_limits


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_two_rounds_real_workers_and_learner(tmp_path):
    root=tmp_path/"iterative"
    report=train_iterative(root,rounds=2,episodes=4,updates=2,workers=1)
    first,second=report["rounds"]
    assert first["previous"] is None
    assert second["previous"]==first["checkpoint"]
    assert first["updates"]==2 and second["updates"]==4
    assert second["transitions"]>first["transitions"]
    assert (root/"round-01"/"frozen"/"manifest.json").is_file()
    assert (root/"round-01"/"optimizer.sqlite3").is_file()
    assert all(r["development"]["split"]=="development" for r in report["rounds"])
    assert report["selected_checkpoint"] in (None,first["checkpoint"],second["checkpoint"])
    assert not report["promotion"] and not report["holdout_evaluated"]
    assert (root/"manifest.json").is_file()
    with pytest.raises(FileExistsError):
        train_iterative(root,rounds=1,episodes=4,updates=1,workers=1)


@pytest.mark.parametrize("args",[(0,4,1,1,0),(2,3,1,1,0),(2,4,65,1,0),(2,4,1,5,0)])
def test_limits(args):
    with pytest.raises(ValueError):
        _limits(*args)


def test_replay_byte_budget_prevents_update(tmp_path,monkeypatch):
    from cvplay import iterative_learning as module
    from cvplay.replay import Transition
    monkeypatch.setattr(module,"MAX_REPLAY_BYTES",1)
    monkeypatch.setattr(module,"_collect_round",lambda *a,**k:[
        Transition("a"*32,0,b"xx",b"yy","a",1,"native",True)])
    with pytest.raises(ValueError,match="capacity"):
        train_iterative(tmp_path/"limited",rounds=1,episodes=4,updates=1,workers=1)
    assert not (tmp_path/"limited"/"manifest.json").exists()
