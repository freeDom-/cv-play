import pytest
from cvplay.skill_refinement import train_refinement,evaluate_refinement
from cvplay.benchmark_v2 import VisualRelay,SEEDS
from cvplay.core import Decision
from cvplay.relative import RelativeSkill,regions
from cvplay.actions import ExtendedAction


class Model:
    def __init__(self):
        self.context=[]
    def decide_action(self,obs,caps,history,goal):
        self.context.append(list(history))
        # Test-only image-derived candidate; no simulator state.
        visible=regions(obs)
        target=next(r for r in visible if r.color==(7,6,1) and r.valid)
        action=ExtendedAction.parse(dict(kind="click",button="left",point=target.point))
        return Decision(action,"Yellow target",RelativeSkill.from_action(obs,action,visible=visible))


def test_model_training_and_frozen_holdout(tmp_path,monkeypatch):
    reset=VisualRelay.reset
    seen=[]
    def tracked(self,seed):
        seen.append(seed)
        return reset(self,seed)
    monkeypatch.setattr(VisualRelay,"reset",tracked)
    model=Model()
    root=tmp_path/"refine"
    report=train_refinement(root,rounds=2,model=model,authorize_model=True)
    assert not report["holdout_evaluated"] and not report["promotion"]
    assert set(seen)<=set(SEEDS["train"])|set(SEEDS["development"])
    assert report["selected_round"]==0
    count=len(model.context)
    seen.clear()
    result=evaluate_refinement(root,report["artifact"])
    assert result["holdout_evaluated"] and result["validated"]
    assert len(model.context)==count
    assert set(seen)<=set(SEEDS["train"])|set(SEEDS["development"])|set(SEEDS["holdout"])


def test_refinement_authorization_and_limits(tmp_path):
    root=tmp_path/"not-created"
    with pytest.raises(ValueError,match="authorization"):
        train_refinement(root,model=Model())
    with pytest.raises(ValueError,match="limits"):
        train_refinement(root,rounds=4)
    assert not root.exists()


def test_refinement_retry_gets_development_feedback(tmp_path):
    class Retry(Model):
        def decide_action(self,obs,caps,history,goal):
            if not any("development_feedback" in row for row in history):
                return Decision(None)
            return super().decide_action(obs,caps,history,goal)
    model=Retry()
    report=train_refinement(tmp_path/"retry",rounds=2,model=model,authorize_model=True)
    assert len(report["rounds"])==2 and report["selected_round"]==1
    assert all(any("development_feedback" in row for row in context) for context in model.context)


def test_training_log_tampering_blocks_holdout(tmp_path):
    root=tmp_path/"refine"
    report=train_refinement(root,rounds=1,model=Model(),authorize_model=True)
    session=report["rounds"][0]["training_sessions"][0]
    log=root/"attempt-00"/"sessions"/session/"events.jsonl"
    log.write_text('{"event":"session_end"}\n',encoding="utf-8")
    with pytest.raises(ValueError,match="audit"):
        evaluate_refinement(root,report["artifact"])
