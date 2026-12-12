import json
import pytest
from cvplay.live_learning_run import run
from cvplay.live_learning import LearningLedger
from cvplay.moving import MovingPuzzle
from cvplay.storage import Profile


def test_offline_learning_persists_across_reopened_profiles(tmp_path):
    p=Profile(tmp_path)
    first=run(p,"moving",authorize=True,authorize_learning=True,seconds=10,episodes=2,actions=32)
    assert first["learning_after"]["trials"]>0
    assert first["learning_after"]["trials"]==sum(e["actions"] for e in first["episodes"] if e["committed"])
    reopened=Profile(tmp_path)
    second=run(reopened,"moving",authorize=True,authorize_learning=True,seconds=10,episodes=2,actions=32)
    assert second["learning_before"]==first["learning_after"]
    assert second["learning_after"]["trials"]>first["learning_after"]["trials"]
    assert second["episodes"][0]["seed"]>first["episodes"][-1]["seed"]
    assert reopened.champion()==(None,[]) and not reopened.history()
    assert second["http_requests"]==0


def test_requires_separate_learning_authorization_and_offline_scope(tmp_path):
    p=Profile(tmp_path)
    with pytest.raises(ValueError,match="authorization"):
        run(p,"moving",authorize=True)
    with pytest.raises(ValueError,match="offline"):
        run(p,"windows",authorize=True,authorize_learning=True)
    with pytest.raises(ValueError,match="pointer"):
        run(p,"stages",authorize=True,authorize_learning=True)


def test_cancel_before_dispatch_no_trials(tmp_path):
    p=Profile(tmp_path)
    result=run(p,"moving",authorize=True,authorize_learning=True,cancelled=lambda:True)
    assert result["stop"]=="cancelled" and result["learning_after"]["trials"]==0


def test_cancel_at_evidence_commit_does_not_persist_episode(tmp_path,monkeypatch):
    p=Profile(tmp_path)
    original=LearningLedger.commit
    cancel=False
    def commit(*args,**kwargs):
        nonlocal cancel
        cancel=True
        return original(*args,**kwargs)
    monkeypatch.setattr(LearningLedger,"commit",commit)
    result=run(p,"moving",authorize=True,authorize_learning=True,seconds=10,episodes=2,actions=32,cancelled=lambda:cancel)
    assert result["stop"]=="cancelled" and result["learning_after"]["trials"]==0
    assert len(result["episodes"])==1 and not result["episodes"][0]["committed"]
    assert result["recording_complete"]


def test_storage_refusal_preserves_first_committed_learning_episode(tmp_path):
    p=Profile(tmp_path)
    counts=[]
    def admission(remaining):
        counts.append(remaining)
        if remaining==1:
            raise ValueError("Insufficient free space for Live Play recording budget and reserve")
    with pytest.raises(ValueError,match="Insufficient free space") as error:
        run(p,"moving",authorize=True,authorize_learning=True,seconds=10,episodes=2,actions=64,admission=admission)
    assert counts==[2,1]
    details=error.value._cvplay_live_progress
    assert details["recording_complete"] and len(details["completed_sessions"])==1
    assert LearningLedger(p,"moving",MovingPuzzle.action_capabilities).summary()["trials"]==details["actions"]>0
    assert len(list((tmp_path/"sessions").iterdir()))==1
