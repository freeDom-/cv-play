from types import SimpleNamespace
import pytest
from PIL import Image

from cvplay.actions import ActionCapabilities
from cvplay.core import Observation, Action, Outcome
from cvplay.credit import CreditPolicy, CreditStore, Trial, returns, train_credit, evaluate_credit
from cvplay.storage import Profile


def test_delayed_first_visit_credit():
    trials = [Trial("a"*64,"a",0,"native",False),
              Trial("a"*64,"a",0,"native",False),
              Trial("b"*64,"b",1,"native",True)]
    result = dict(returns(trials))
    assert result["a"*64,"a"] == pytest.approx(.95**2)
    assert result["b"*64,"b"] == 1
    assert returns(trials[:-1]) is None
    assert returns([Trial("a"*64,"a",1,"visual_proxy",True)]) is None
    assert returns([Trial("a"*64,"a",None,"native",True)]) is None


def test_credit_atomic_scope_and_policy(tmp_path):
    profile = Profile(tmp_path)
    caps = ActionCapabilities(("a","b"))
    store = CreditStore(profile,"test",caps)
    obs = Observation.from_image(Image.new("RGB",(32,32),"red"))
    result = SimpleNamespace(session="a"*32,steps=2,terminal=True,unknown_rewards=0)
    trials = [Trial(obs.digest,"b",0,"native",False),
              Trial("b"*64,"a",1,"native",True)]
    for i, t in enumerate(trials):
        profile.record(result.session,i,t.state,"b"*64,t.action,"",t.reward,None,reward_source=t.source)
    assert store.commit(0,0,result,trials)
    revision,values = store.snapshot()
    assert revision == 1
    assert CreditPolicy(values,0).decide(obs,caps.keys,[],"test").action == Action("b")
    with pytest.raises(RuntimeError,match="changed"):
        store.commit(0,0,result,trials)
    with pytest.raises(ValueError,match="scope"):
        CreditStore(profile,"test",ActionCapabilities(("a",)))
    assert profile.champion() == (None,[])


def test_incomplete_trajectory_not_learned(tmp_path):
    profile = Profile(tmp_path)
    store = CreditStore(profile,"test",ActionCapabilities(("a",)))
    result = SimpleNamespace(session="a"*32,steps=1,terminal=False,unknown_rewards=0)
    profile.record(result.session,0,"a"*64,"b"*64,"a","",0,None,reward_source="native")
    assert not store.commit(0,0,result,[Trial("a"*64,"a",0,"native",False)])
    assert store.snapshot() == (1,{})


def test_tictactoe_training_and_heldout_report(tmp_path):
    profile = Profile(tmp_path)
    trained = train_credit(profile,"tictactoe",episodes=2,max_steps=12)
    assert trained["revision"] == 2
    assert trained["promotion"] is False
    report = evaluate_credit(profile,"tictactoe",max_steps=12)
    assert report["revision"] == 2
    assert report["baseline"]["http_requests"] == report["candidate"]["http_requests"] == 0
    assert report["promotion"] is False
    assert len(report["results"]["candidate"]) == 8
    assert profile.champion() == (None,[])


def test_mismatched_feedback_cannot_commit(tmp_path):
    profile = Profile(tmp_path)
    store = CreditStore(profile,"test",ActionCapabilities(("a",)))
    result = SimpleNamespace(session="a"*32,steps=1,terminal=True,unknown_rewards=0)
    profile.record(result.session,0,"a"*64,"b"*64,"a","",0,None,reward_source="native")
    with pytest.raises(ValueError,match="disagrees"):
        store.commit(0,0,result,[Trial("a"*64,"a",1,"native",True)])
    assert store.snapshot() == (0,{})


def test_evaluate_requires_existing_credit_scope(tmp_path):
    profile = Profile(tmp_path)
    with pytest.raises(ValueError,match="No trained"):
        evaluate_credit(profile,"tictactoe")


def test_delayed_chain_learns_without_rules(monkeypatch,tmp_path):
    from cvplay.benchmarks import BENCHMARKS

    class Chain:
        allowed_keys = ("a","b")
        def reset(self,seed):
            self.stage = 0
        def observe(self):
            return Observation.from_image(Image.new("RGB",(32,32),("red","blue","green")[self.stage]))
        def act(self,action):
            correct = ("b","a")[self.stage]
            if action.key != correct:
                return Outcome(-1,True)
            self.stage += 1
            return Outcome(1 if self.stage == 2 else 0,self.stage == 2)
        def close(self):
            pass

    monkeypatch.setitem(BENCHMARKS,"chain",(Chain,"Reach terminal reward"))
    profile = Profile(tmp_path)
    trained = train_credit(profile,"chain",episodes=40,max_steps=2)
    assert trained["accepted"] == 40
    report = evaluate_credit(profile,"chain",max_steps=2)
    assert report["candidate"]["mean_reward"] == 1
    assert report["improved"]
    assert report["promotion"] is False
