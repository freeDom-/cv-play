import pytest
from cvplay.adaptive_strategy import train_strategy,evaluate_strategy,ROUNDS
from cvplay.benchmark_games import SPLIT_SEEDS
from cvplay.transfer_game import TransferChallenge


def test_strategy_selection_uses_same_target_and_no_holdout(tmp_path,monkeypatch):
    reset=TransferChallenge.reset
    seen=[]
    def track(self,seed):
        seen.append(seed)
        return reset(self,seed)
    monkeypatch.setattr(TransferChallenge,"reset",track)
    root=tmp_path/"strategy"
    report=train_strategy(root)
    assert [r["name"] for r in report["candidates"]]==["adaptive","relative"]
    assert set(seen)==set(SPLIT_SEEDS["train"])|set(SPLIT_SEEDS["development"])
    for row in report["candidates"]:
        assert len(row["training"])==len(SPLIT_SEEDS["train"])*ROUNDS
        assert row["training"][0]["level"]==1
    assert not report["holdout_evaluated"]
    seen.clear()
    evaluation=evaluate_strategy(root,report["artifact"])
    assert evaluation["selected"]==report["selected"]
    assert not evaluation["promotion"]
    assert set(seen)<=set(SPLIT_SEEDS["train"])|set(SPLIT_SEEDS["development"])|set(SPLIT_SEEDS["holdout"])
    if report["selected"] is None:
        assert not evaluation["holdout_evaluated"]
        assert not set(seen)&set(SPLIT_SEEDS["holdout"])
    else:
        assert evaluation["holdout_evaluated"]


def test_candidate_only_transfer_strategy(tmp_path):
    from cvplay.anchor_game import AnchorPuzzle
    from cvplay.discovery import RelativeActionModel
    from cvplay.engine import train_iteration
    from cvplay.knowledge_library import export_champion
    from cvplay.storage import Profile
    source=Profile(tmp_path/"anchor")
    source.bind_environment("anchors")
    report=train_iteration(AnchorPuzzle,source,RelativeActionModel(),"Locate target",episodes=8,max_steps=4,seed=10)
    library=tmp_path/"library"
    export_champion(source.root,library,"anchors",report["promoted"])
    result=train_strategy(tmp_path/"target",library=library)
    assert len(result["candidates"])==3
    transfer=result["candidates"][-1]
    assert transfer["name"]=="transfer-relative"
    assert all(entry["authority"]=="candidate-only" for entry in result["entries"])
    assert transfer["training"][0]["reward"]==1
    assert not result["promotion"]


def test_frozen_phase_policy_does_not_conflict_with_later_skill():
    from cvplay.adaptive_strategy import PhasePolicy,CAPS
    from cvplay.relative import Anchor,RelativeSkill
    from cvplay.actions import ExtendedAction
    template=ExtendedAction.parse(dict(kind="click",button="left",point=[0,0]))
    first=RelativeSkill(Anchor((7,6,1)),template)
    second=RelativeSkill(Anchor((2,5,7)),template)
    env=TransferChallenge()
    env.reset(SPLIT_SEEDS["development"][0])
    policy=PhasePolicy({"first":[first],"second":[second]})
    obs=env.observe()
    action=policy.decide_action(obs,CAPS,[],"test").action
    assert action==first.resolve(obs)
    result=env.act(action)
    assert result.reward==1 and not result.terminal
    action=policy.decide_action(env.observe(),CAPS,[{"reward":1,"reward_source":"native"}],"test").action
    assert env.act(action).terminal
    env.close()
