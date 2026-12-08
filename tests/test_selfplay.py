from contextlib import closing
import json

import pytest

torch=pytest.importorskip("torch")

from cvplay.algorithms import create_algorithm
from cvplay.benchmark_games import SPLIT_SEEDS
from cvplay.core import Action,Decision
from cvplay.neural_training import NeuralCheckpoints,ReadOnlyNeuralProfile,state_digest
from cvplay.selfplay_game import TakeawayDuel,GAME
from cvplay.selfplay import play_match,tournament,promotion_gate,train_selfplay,evaluate_selfplay,SelfplayStore
from cvplay.storage import Profile,canonical


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


class Fixed:
    def __init__(self,key):
        self.key=key
    def decide(self,obs,allowed_keys,history,goal):
        return Decision(Action(self.key))


def test_balanced_native_tournament_and_scope(tmp_path):
    a=Fixed("a")
    row=play_match(tmp_path,a,a,seed=SPLIT_SEEDS["development"][0],role=0)
    assert row["reward"] in (-1,1) and 1<=row["plies"]<=9
    pair=tournament(a,a,split="development")
    assert pair["summary"]["matches"]==16
    assert pair["summary"]["score"]==0
    assert pair["summary"]["first_score"]==-pair["summary"]["second_score"]
    random=tournament(a,None,split="development",random_opponent=True)
    assert not promotion_gate(dict(head_to_head=pair,candidate_random=random,champion_random=random))
    with pytest.raises(ValueError):
        promotion_gate(dict(head_to_head=tournament(a,a,split="holdout"),candidate_random=random,champion_random=random))
    with pytest.raises(ValueError):
        play_match(tmp_path,Fixed("f12"),a,seed=SPLIT_SEEDS["train"][0],role=0)
    env=TakeawayDuel()
    env.reset(SPLIT_SEEDS["train"][0])
    with pytest.raises(RuntimeError):
        env.act(1,Action("a"))


def test_frozen_generations_and_role_balanced_promotion(tmp_path,monkeypatch):
    reset=TakeawayDuel.reset
    seen=[]
    def track(self,seed):
        seen.append(seed)
        return reset(self,seed)
    monkeypatch.setattr(TakeawayDuel,"reset",track)
    root=tmp_path/"selfplay"
    result=train_selfplay(root,generations=2,matches=256,seed=0)
    assert set(seen)==set(SPLIT_SEEDS["train"])|set(SPLIT_SEEDS["development"])
    assert not result["holdout_evaluated"]
    assert len(result["generations"])==3
    assert result["champion"]!=result["initial"]
    profile=Profile(root)
    store=SelfplayStore(profile)
    assert store.generations()==result["generations"]
    checkpoints=NeuralCheckpoints(ReadOnlyNeuralProfile(root),GAME)
    initial,_=checkpoints.load(result["initial"])
    initial_digest=state_digest(initial)
    pool=[result["initial"]]
    parent=result["initial"]
    for row in result["generations"][1:]:
        assert row["parent"]==parent
        assert row["promoted"]==promotion_gate(row["report"])
        _,training=checkpoints.load(row["checkpoint"])
        assert training["parent"]==parent and training["opponents"]==pool
        assert training["updates"]==64
        assert len(training["matches"])==256
        for i in range(0,len(training["matches"]),2):
            first,second=training["matches"][i:i+2]
            assert first["role"]==0 and second["role"]==1
            assert first["seed"]==second["seed"] and first["opponent"]==second["opponent"]
            assert first["seed"] in SPLIT_SEEDS["train"]
        if row["promoted"]:
            parent=row["checkpoint"]
            pool.append(parent)
    seen.clear()
    evaluated=evaluate_selfplay(root)
    assert set(seen)==set(SPLIT_SEEDS["holdout"])
    assert evaluated["champion"]==result["champion"] and not evaluated["promotion"]
    assert state_digest(checkpoints.load(result["initial"])[0])==initial_digest
    assert store.generations()==result["generations"]
    # The promotion API derives the benchmark itself; stale parents fail before evaluation.
    with pytest.raises(RuntimeError,match="changed"):
        store.commit(1,result["generations"][1]["checkpoint"],result["initial"])
    with pytest.raises(FileExistsError):
        train_selfplay(root,generations=1,matches=16)
    with closing(store.connect(write=True)) as db,db:
        db.execute("UPDATE generations SET report='{}' WHERE generation=1")
    with pytest.raises(ValueError):
        evaluate_selfplay(root)
