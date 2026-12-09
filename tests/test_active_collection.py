from dataclasses import replace
from io import BytesIO

from PIL import Image
import pytest

from cvplay.actions import ActionCapabilities
from cvplay.active_collection import CollectionLedger
from cvplay.core import Action, Decision, Observation
from cvplay.replay import Transition


class Greedy:
    keys=("a","s","d")
    def decide(self,*args):
        return Decision(Action("a"),"greedy")


def observation():
    raw=BytesIO()
    Image.new("RGB",(48,48),(50,70,90)).save(raw,format="PNG")
    return Observation(raw.getvalue(),0.)


def collect(ledger,seed=7,epsilon=1.,steps=3):
    obs=observation()
    actor=ledger.episode(Greedy(),seed,epsilon)
    rows,history=[],[]
    for i in range(steps):
        key=actor.decide(obs,Greedy.keys,history,"").action.key
        rows.append(Transition("a"*32,i,obs.png,obs.png,key,0.,"native",False))
        history.append(dict(before=obs.digest,key=key,after=obs.digest))
    return actor,rows


def test_active_exploration_covers_actions_without_reward_shaping():
    caps=ActionCapabilities(Greedy.keys)
    ledger=CollectionLedger(caps,guided=True)
    actor,rows=collect(ledger)
    assert len({r.action for r in rows})==3
    assert ledger.diagnostics()["actions"]==0
    ledger.commit(actor,rows,step_budget=3)
    report=ledger.diagnostics()
    assert report["distinct_coarse_state_actions"]==3
    assert report["total_native_reward"]==0 and not report["intrinsic_reward"]
    assert report["exploratory_actions"]==3
    with pytest.raises(ValueError,match="stale"):
        ledger.commit(actor,rows,step_budget=3)


def test_control_and_guided_share_exploration_draws_and_greedy_policy():
    caps=ActionCapabilities(Greedy.keys)
    a=CollectionLedger(caps,guided=True)
    b=CollectionLedger(caps,guided=False)
    x,_=collect(a,epsilon=.5,steps=12)
    y,_=collect(b,epsilon=.5,steps=12)
    assert [t[-1] for t in x.trace]==[t[-1] for t in y.trace]
    for first,second in zip(x.trace,y.trace):
        if not first[-1]:
            assert first[2]==second[2]=="a"


def test_invalid_recording_cannot_change_ledger():
    ledger=CollectionLedger(ActionCapabilities(Greedy.keys),guided=True)
    actor,rows=collect(ledger)
    before=ledger.diagnostics()
    with pytest.raises(ValueError):
        ledger.commit(actor,[replace(rows[0],reward_source="visual_proxy"),*rows[1:]],step_budget=3)
    with pytest.raises(ValueError,match="Incomplete"):
        ledger.commit(actor,rows,step_budget=4)
    with pytest.raises(ValueError,match="differs"):
        ledger.commit(actor,[replace(rows[0],action="invalid"),*rows[1:]],step_budget=3)
    assert ledger.diagnostics()==before


def test_paired_active_comparison(tmp_path):
    torch=pytest.importorskip("torch")
    from cvplay.qualification_v2 import train_comparison,evaluate_comparison
    prev=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        root=tmp_path/"comparison"
        trained=train_comparison(root,games=("racing",),
            algorithms=("dqn-active-v1","dqn-epsilon-control-v1"),episodes=2,steps=4,repetitions=1)
        arms=trained["games"]["racing"]["algorithms"]
        for name,guided in (("dqn-active-v1",True),("dqn-epsilon-control-v1",False)):
            row=arms[name][0]
            assert row["updates"]==2
            assert row["collection"]["guided"] is guided
            assert row["collection"]["actions"]==sum(r["steps"] for r in row["training"])
            assert not row["collection"]["intrinsic_reward"]
        assert not trained["holdout_evaluated"]
        assert evaluate_comparison(root,trained["artifact"])["holdout_evaluated"]
    finally:
        torch.set_num_threads(prev)


def test_duplicate_session_and_stale_episode_are_rejected():
    ledger=CollectionLedger(ActionCapabilities(Greedy.keys),guided=True)
    actor,rows=collect(ledger)
    stale,old_rows=collect(ledger,seed=8)
    ledger.commit(actor,rows,step_budget=3)
    with pytest.raises(ValueError,match="stale"):
        ledger.commit(stale,old_rows,step_budget=3)
    before=ledger.diagnostics()
    new,duplicate=collect(ledger,seed=9)
    with pytest.raises(ValueError,match="Incomplete"):
        ledger.commit(new,duplicate,step_budget=3)
    assert ledger.diagnostics()==before
