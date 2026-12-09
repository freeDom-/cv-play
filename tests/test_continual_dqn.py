from contextlib import closing
import json
import pytest

torch=pytest.importorskip("torch")

from cvplay.algorithms import create_algorithm
from cvplay.continual_dqn import ContinualDQN
from cvplay.demo import DemoGame
from cvplay.engine import run_episode
from cvplay.neural_training import NeuralCheckpoints,ReadOnlyNeuralProfile
from cvplay.storage import Profile


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def recordings(root):
    profile=Profile(root)
    profile.bind_environment("stages")
    sessions=[]
    for seed in range(3):
        env=DemoGame()
        env.reset(seed)
        row=run_episode(env,profile,create_algorithm("key-v1"),"Explore",learn=True,
                        mode="train",max_steps=8,refresh_unchanged=True)
        sessions.append(row.session)
    return sessions


def test_exact_interrupted_resume_and_append(tmp_path):
    source=tmp_path/"source"
    sessions=recordings(source)
    a=ContinualDQN.create(tmp_path/"a",source,sessions[:1],updates=4,seed=7)
    b=ContinualDQN.create(tmp_path/"b",source,sessions[:1],updates=4,seed=7)
    with pytest.raises(ValueError,match="Complete"):
        a.append(source,sessions[1:],updates=4)
    a.advance(source,updates=4)
    b.advance(source,updates=1)
    b=ContinualDQN(b.root)
    b.advance(source,updates=3)
    assert a.status()==b.status()
    first=a.status()
    for run in (a,b):
        run.append(source,sessions[1:],updates=4)
        assert not run.status()["stage_complete"]
    a.advance(source,updates=4)
    b.advance(source,updates=2)
    ContinualDQN(b.root).advance(source,updates=2)
    assert a.status()==b.status()
    assert a.status()["metadata"]["cursor"]==8
    assert a.status()["policy_sha256"]!=first["policy_sha256"]
    assert a.status()["replay_transitions"]>first["replay_transitions"]
    with pytest.raises(ValueError,match="already admitted"):
        a.append(source,sessions[:1])
    out=a.export(source,tmp_path/"export")
    model,metadata=NeuralCheckpoints(ReadOnlyNeuralProfile(tmp_path/"export"),"stages").load(out["checkpoint"])
    from cvplay.neural_training import state_digest
    assert state_digest(model)==a.status()["policy_sha256"]
    assert not metadata["promotion"] and not out["holdout_evaluated"]


def test_changed_replay_fails_before_update(tmp_path):
    source=tmp_path/"source"
    sessions=recordings(source)
    run=ContinualDQN.create(tmp_path/"run",source,sessions[:1])
    before=run.status()
    path=source/"sessions"/sessions[0]/"events.jsonl"
    events=[json.loads(line) for line in path.read_text().splitlines()]
    name=next(e["before"] for e in events if e["event"]=="action_request")
    (path.parent/name).write_bytes(b"bad")
    with pytest.raises(ValueError,match="checksum"):
        run.advance(source)
    assert run.status()==before


def test_checkpoint_compare_and_swap(tmp_path):
    source=tmp_path/"source"
    sessions=recordings(source)
    run=ContinualDQN.create(tmp_path/"run",source,sessions[:1])
    rev,checksum,ident,meta,trainer,rng=run._load()
    _,items=run._replay(source,meta)
    trainer.update(items[:1])
    meta["cursor"]+=1
    run.advance(source)
    with pytest.raises(RuntimeError,match="changed"):
        run._save(rev,checksum,ident,meta,trainer,rng)
    assert run.status()["metadata"]["cursor"]==1


def test_corrupt_metadata_and_separate_store(tmp_path):
    source=tmp_path/"source"
    sessions=recordings(source)
    with pytest.raises(ValueError,match="separate"):
        ContinualDQN.create(source/"nested",source,sessions[:1])
    run=ContinualDQN.create(tmp_path/"run",source,sessions[:1])
    with closing(run._connect(True)) as db,db:
        db.execute("UPDATE state SET metadata='{}'")
    with pytest.raises(ValueError,match="checksum"):
        run.status()


def test_failed_update_preserves_completed_boundary(tmp_path,monkeypatch):
    from cvplay.dqn import DQNTrainer
    source=tmp_path/"source"
    sessions=recordings(source)
    run=ContinualDQN.create(tmp_path/"run",source,sessions[:1],updates=4)
    reference=ContinualDQN.create(tmp_path/"reference",source,sessions[:1],updates=4)
    reference.advance(source,updates=4)
    real=DQNTrainer.update
    def fail_after_step(self,batch):
        result=real(self,batch)
        if self.updates==2:
            raise RuntimeError("Injected interrupted update")
        return result
    monkeypatch.setattr(DQNTrainer,"update",fail_after_step)
    with pytest.raises(RuntimeError,match="interrupted"):
        run.advance(source,updates=4)
    assert run.status()["metadata"]["cursor"]==1
    monkeypatch.setattr(DQNTrainer,"update",real)
    ContinualDQN(run.root).advance(source,updates=4)
    assert run.status()==reference.status()
