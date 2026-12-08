import pytest

from cvplay.benchmark_games import SPLIT_SEEDS
from cvplay.core import Observation
from cvplay.dynamic_planning import Curriculum,PlannerPolicy,best_plan,train_planner,evaluate_planner,load_planner
from cvplay.generated_simulator import Simulator,generate_simulator
from cvplay.reasoning_artifacts import ReasoningArtifacts
from cvplay.reasoning_data import encode_features
from cvplay.reasoning_game import ReasoningRelay,CAPS
from cvplay.storage import canonical
from cvplay.world_model import train_world


def test_curriculum_adapts_to_native_feedback():
    c=Curriculum()
    assert [c.observe(True) for _ in range(3)]==[1,1,2]
    assert c.observe(False)==2
    assert c.observe(False)==1
    assert [c.observe(True) for _ in range(3)]==[1,1,2]
    with pytest.raises(ValueError):
        c.observe(1)


def test_planner_replans_after_failed_edge(monkeypatch):
    from cvplay import dynamic_planning
    from PIL import Image
    start=(("region",(16,16,16),1),)
    middle=(("region",(48,48,48),1),)
    end=(("region",(80,80,80),1),)
    def row(src,key,dst,reward,terminal):
        return dict(state=encode_features(src),action=key,outcome=dict(state=encode_features(dst),reward=reward,
                     terminal=terminal),support=4,confidence=1.)
    rows=[row(start,"a",middle,0,False),row(start,"s",end,1,True),row(middle,"a",end,2,True)]
    rows.sort(key=lambda r:(canonical(r["state"]),r["action"]))
    sim=Simulator(rows,[encode_features(start)])
    assert [e.action for e in best_plan(sim,start).edges]==["a","a"]
    assert [e.action for e in best_plan(sim,start,horizon=1).edges]==["s"]
    obs=Observation.from_image(Image.new("RGB",(32,32),"red"))
    monkeypatch.setattr(dynamic_planning,"features",lambda _:start)
    policy=PlannerPolicy(sim)
    assert policy.decide(obs,CAPS.keys,[],"").action.key=="a"
    history=[dict(before=obs.digest,after=obs.digest,key="a",reward=0,reward_source="native")]
    assert policy.decide(obs,CAPS.keys,history,"").action.key=="s"
    assert policy.recoveries==1
    with pytest.raises(ValueError,match="provenance"):
        policy.decide(obs,CAPS.keys,[dict(before=obs.digest,after=obs.digest,key="s",reward=0,reward_source="visual_proxy")],"")
    exhausted=PlannerPolicy(sim,max_recoveries=0)
    exhausted.decide(obs,CAPS.keys,[],"")
    assert exhausted.decide(obs,CAPS.keys,history,"").action is None
    assert exhausted.stop=="recovery_budget"


def test_planning_curriculum_real_reserved_evaluation(tmp_path,monkeypatch):
    reset=ReasoningRelay.reset
    seen=[]
    def track(self,seed):
        seen.append(seed)
        return reset(self,seed)
    monkeypatch.setattr(ReasoningRelay,"reset",track)
    root=tmp_path/"world"
    world=train_world(root)
    sim=generate_simulator(root,world["artifact"])
    seen.clear()
    result=train_planner(root,sim["artifact"])
    assert set(seen)==set(SPLIT_SEEDS["train"])|set(SPLIT_SEEDS["development"])
    assert result["accepted"] and result["final_level"]==2
    assert [row["level"] for row in result["curriculum"][:4]]==[1,1,1,2]
    assert all(row["success"] for row in result["curriculum"])
    assert not result["holdout_evaluated"]
    seen.clear()
    evaluated=evaluate_planner(root,result["artifact"])
    assert set(seen)==set(SPLIT_SEEDS["holdout"])
    assert evaluated["validated"] and not evaluated["native_policy_promotion"]
    assert evaluated["holdout_frame_overlap"]==0
    summary=evaluated["evaluation"]["summary"]
    assert summary["planner"]["success_rate"]==1 and summary["planner"]["mean_reward"]==1
    assert summary["planner"]["mean_reward"]>summary["random"]["mean_reward"]
    assert summary["planner"]["prediction_mismatches"]==0
    store=ReasoningArtifacts(root)
    payload=store.load("planning-v1",result["artifact"])
    modified=store.load("planning-v1",result["artifact"])
    modified["curriculum"][0]["plans"][0]["predicted_reward"]=1
    bad_plan=store.save("planning-v1",modified)
    with pytest.raises(ValueError,match="frozen graph"):
        load_planner(root,bad_plan)
    payload["curriculum"][0]["next_level"]=2
    bad=store.save("planning-v1",payload)
    with pytest.raises(ValueError,match="progression"):
        load_planner(root,bad)
