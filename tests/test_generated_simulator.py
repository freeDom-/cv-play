from contextlib import closing
import pytest

from cvplay.benchmark_games import SPLIT_SEEDS
from cvplay.generated_simulator import generate_simulator,evaluate_simulator,load_simulator,Simulator
from cvplay.reasoning_game import ReasoningRelay
from cvplay.reasoning_artifacts import ReasoningArtifacts
from cvplay.world_model import train_world


def test_generated_graph_executes_and_predicts_reserved_trajectories(tmp_path,monkeypatch):
    reset=ReasoningRelay.reset
    seen=[]
    def track(self,seed):
        seen.append(seed)
        return reset(self,seed)
    monkeypatch.setattr(ReasoningRelay,"reset",track)
    root=tmp_path/"world"
    world=train_world(root)
    seen.clear()
    result=generate_simulator(root,world["artifact"])
    assert set(seen)==set(SPLIT_SEEDS["development"])
    assert result["accepted"] and not result["holdout_evaluated"]
    assert result["development"]["trajectory_accuracy"]==1
    simulator,payload,_=load_simulator(root,result["artifact"])
    assert not hasattr(simulator,"act") and not hasattr(simulator,"observe")
    rollout=simulator.rollout(simulator.starts[0],["a","s"])
    assert rollout["simulated_terminal"] and rollout["simulated_return"]==1
    assert all(s["reward_source"]=="simulated" for s in rollout["steps"])
    assert not rollout["native_authority"]
    failure=simulator.rollout(simulator.starts[0],["s","a"])
    assert len(failure["steps"])==1 and failure["simulated_return"]==-1
    assert simulator.rollout((),["a"])["stop"]=="unsupported"
    with pytest.raises(ValueError):
        simulator.rollout(simulator.starts[0],["a","f12"])
    seen.clear()
    evaluation=evaluate_simulator(root,result["artifact"])
    assert set(seen)==set(SPLIT_SEEDS["holdout"])
    assert evaluation["validated"] and evaluation["holdout_frame_overlap"]==0
    assert evaluation["metrics"]["trajectory_accuracy"]==evaluation["metrics"]["joint_accuracy"]==1
    assert not evaluation["promotion"] and not evaluation["native_authority"]
    store=ReasoningArtifacts(root)
    altered=store.load("simulator-v1",result["artifact"])
    altered["edges"][0]["outcome"]["reward"]=.5
    bad=store.save("simulator-v1",altered)
    with pytest.raises(ValueError,match="frozen world model"):
        load_simulator(root,bad)
    with closing(store.connect(True)) as db,db:
        db.execute("UPDATE artifacts SET data=data||' ' WHERE id=?",(result["artifact"],))
    with pytest.raises(ValueError,match="corrupted"):
        evaluate_simulator(root,result["artifact"])
