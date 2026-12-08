from PIL import Image
import pytest

from cvplay.core import Observation, Outcome
from cvplay.mechanics import MechanicsStore, parse_sequences
from cvplay.storage import Profile


class Chain:
    allowed_keys = ("a","b")
    def reset(self, seed):
        self.stage = 0
    def observe(self):
        return Observation.from_image(Image.new("RGB",(32,32),("red","blue","green")[self.stage]))
    def act(self, action):
        if action.key != ("b","a")[self.stage]:
            return Outcome(-1,True)
        self.stage += 1
        return Outcome(1 if self.stage == 2 else 0,self.stage == 2)
    def close(self):
        pass


def test_discover_unknown_sequence(tmp_path):
    profile = Profile(tmp_path)
    store = MechanicsStore(profile)
    report = store.discover("chain",Chain,"Reach terminal reward",limit=4,trials=2)
    supported = [h for h in report["hypotheses"] if h["status"]=="supported"]
    assert len(supported) == 1
    assert [report["catalog"][i]["key"] for i in supported[0]["sequence"]] == ["b","a"]
    assert supported[0]["counts"] == {"supported":2}
    assert store.get(report["id"]) == store.list()[0]
    assert profile.history() == []
    assert profile.champion() == (None,[])


@pytest.mark.parametrize("raw",[
    {"sequences":[[0,2]]}, {"sequences":[[0,True]]},
    {"sequences":[[0,1],[0,1]]}, {"sequences":[[0]]},
    {"sequences":[[0,1]],"action":"a"}])
def test_bad_proposals(raw):
    with pytest.raises(ValueError):
        parse_sequences(raw,2,2,4)


def test_model_cannot_expand_catalog(tmp_path):
    class BadModel:
        def propose_sequences(self,*args,**kwargs):
            return {"sequences":[[0,99]]}
    profile = Profile(tmp_path)
    store = MechanicsStore(profile)
    with pytest.raises(ValueError):
        store.discover("chain",Chain,"Test",model=BadModel())
    assert store.list() == []
    assert not (tmp_path/"sessions").exists()


def test_excludes_profile_evaluation_seeds(tmp_path):
    profile = Profile(tmp_path)
    profile.evaluation_seeds((100,101))
    result = MechanicsStore(profile).discover("chain",Chain,"Test",limit=4)
    assert result["seeds"] == [102,103]


def test_refinement_excludes_prior_sequences(tmp_path):
    store = MechanicsStore(Profile(tmp_path))
    first = store.discover("chain",Chain,"Test",limit=2)
    second = store.discover("chain",Chain,"Test",limit=2,refine=first["id"])
    a = {tuple(h["sequence"]) for h in first["hypotheses"]}
    b = {tuple(h["sequence"]) for h in second["hypotheses"]}
    assert not a & b
    assert len(second["tested_sequences"]) == 4 and second["parent"] == first["id"]
    with pytest.raises(ValueError,match="All sequences"):
        store.discover("chain",Chain,"Test",limit=2,refine=second["id"])
    with pytest.raises(ValueError,match="scope"):
        store.discover("chain",Chain,"Test",length=3,refine=first["id"])


def test_unknown_reward_inconclusive(tmp_path):
    class Unknown(Chain):
        def act(self,action):
            outcome = super().act(action)
            return Outcome(None,outcome.terminal)
    report = MechanicsStore(Profile(tmp_path)).discover("chain",Unknown,"Test",limit=4)
    assert all(h["status"]=="inconclusive" for h in report["hypotheses"])


def test_model_validates_budget_before_request(monkeypatch):
    from cvplay.models import OpenAIModel
    from cvplay.actions import ActionCapabilities
    from cvplay.core import Action
    model = OpenAIModel("http://127.0.0.1:1234/v1","test")
    def fail(*args):
        raise AssertionError("Unexpected HTTP request")
    monkeypatch.setattr(model,"_chat",fail)
    env = Chain()
    env.reset(0)
    with pytest.raises(ValueError,match="budget"):
        model.propose_sequences(env.observe(),ActionCapabilities(("a",)),[Action("a")],"Test",length=4,limit=1)


def test_remote_mechanics_requires_authorization(tmp_path):
    from cvplay.cli import main
    with pytest.raises(SystemExit) as exc:
        main(["--profile",str(tmp_path),"mechanics-discover","--game","stages",
              "--endpoint","http://127.0.0.1:1234/v1","--model","test"])
    assert exc.value.code == 2
    assert not (tmp_path/"sessions").exists()
