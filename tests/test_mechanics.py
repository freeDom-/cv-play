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
