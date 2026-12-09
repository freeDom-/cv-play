import json
from hashlib import sha256
from PIL import Image,ImageDraw
import pytest

from cvplay.actions import ActionCapabilities
from cvplay.core import Observation, Outcome
from cvplay.storage import Profile, Recording
from cvplay.operator_demonstrations import record, fit, validate, SEEDS, CandidateHints, suggest
from cvplay.visual_exploration import VisualExplorer
from cvplay.hybrid import run_hybrid


class OperatorFixture:
    allowed_keys=("a","s")
    action_capabilities=ActionCapabilities(allowed_keys)
    def reset(self,seed):
        self.seed=seed
        self.step=0
    def observe(self):
        image=Image.new("RGB",(160,120),(24,24,24))
        color=(240,32,32) if self.step%2==0 else (32,224,32)
        ImageDraw.Draw(image).rectangle((50,40,89,79),fill=color)
        marker=self.seed.to_bytes(4,"big")
        image.putpixel((0,0),tuple(marker[:3]))
        image.putpixel((1,0),(marker[3],self.step,1))
        return Observation.from_image(image)
    def act(self,action):
        self.action_capabilities.authorize(action)
        self.step+=1
        return Outcome(None,self.step==4)
    def close(self):
        pass


@pytest.fixture
def registered(monkeypatch):
    from cvplay import operator_demonstrations
    monkeypatch.setattr(operator_demonstrations,"environments",lambda:{"operator-test":OperatorFixture})
    return "operator-test"


def choose(obs,keys,step):
    return "a" if obs.pixel(.4,.5)[0]>100 else "s"


def manifest(profile,game,split):
    result=[]
    for seed in SEEDS[split][:2]:
        row=record(profile,game,split=split,seed=seed,choose=choose,steps=4,authorize=True)
        assert row["steps"]==4 and row["reward"] is None
        result.append(dict(id=row["session"],log_sha256=row["log_sha256"],seed=seed))
    return dict(schema_version=1,game=game,sessions=result)


def test_operator_record_and_independent_imitation(tmp_path,registered):
    profile=Profile(tmp_path/"source")
    train,dev,holdout=[manifest(profile,registered,s) for s in ("train","development","holdout")]
    assert not profile.history() and profile.champion()==(None,[])
    output=tmp_path/"artifact"
    result=fit(profile.root,output,train,dev)
    assert result["accepted"] and not result["native_authority"]
    evaluated=validate(profile.root,output,result["artifact"],holdout)
    assert evaluated["validated"] and not evaluated["action_authority"]
    hints=CandidateHints(profile.root,output,result["artifact"],registered,OperatorFixture.action_capabilities)
    env=OperatorFixture()
    env.reset(SEEDS["train"][3])
    policy=VisualExplorer(env.action_capabilities,hints=hints)
    recording=Recording(tmp_path/"experiment")
    report=run_hybrid(env,(),lambda _:pytest.fail("Unexpected remote call"),
                    seconds=2,interval_ms=10,max_age_ms=1000,max_actions=4,
                    max_requests=0,local_policy=policy,recording=recording)
    assert report["exploration"]["operator_hint_matches"]==2
    assert report["reward"] is None and not report["promotion"]
    events=[json.loads(line) for line in (profile.root/"sessions"/train["sessions"][0]["id"]/"events.jsonl").read_text().splitlines()]
    assert all(e["source"]=="operator" for e in events if e["event"]=="action_request")


def test_unknown_or_ambiguous_prior_abstains():
    features=(("region",(240,48,48),1),)
    assert suggest(features,{"a":[features],"s":[]})=="a"
    assert suggest(features,{"a":[features],"s":[features]}) is None
    assert suggest((),{"a":[features],"s":[]}) is None


def test_wrong_seed_or_missing_authorization(tmp_path,registered):
    profile=Profile(tmp_path)
    with pytest.raises(ValueError,match="authorization"):
        record(profile,registered,split="train",seed=SEEDS["train"][0],choose=choose)
    with pytest.raises(ValueError,match="split seed"):
        record(profile,registered,split="train",seed=SEEDS["holdout"][0],choose=choose,authorize=True)
    with pytest.raises(ValueError):
        record(profile,registered,split="train",seed=SEEDS["train"][0],
               choose=lambda *args:"z",authorize=True)


def test_untrusted_recording_cannot_be_imported(tmp_path,registered):
    from cvplay.engine import run_episode
    from cvplay.core import Decision,Action
    profile=Profile(tmp_path/"source")
    class Policy:
        def decide(self,*args):
            return Decision(Action("a"))
    env=OperatorFixture()
    seed=SEEDS["train"][0]
    env.reset(seed)
    row=run_episode(env,profile,Policy(),"Not a human demonstration",max_steps=4)
    log=profile.root/"sessions"/row.session/"events.jsonl"
    train=dict(schema_version=1,game=registered,sessions=[dict(id=row.session,
                    log_sha256=sha256(log.read_bytes()).hexdigest(),seed=seed)])
    dev=manifest(profile,registered,"development")
    with pytest.raises(ValueError,match="explicit operator demonstration"):
        fit(profile.root,tmp_path/"artifact",train,dev)


def test_replay_rejects_mislabeled_seed_even_with_matching_metadata(tmp_path,registered):
    from cvplay import operator_demonstrations as demonstrations
    from cvplay.storage import canonical
    profile=Profile(tmp_path/"source")
    train=manifest(profile,registered,"train")
    dev=manifest(profile,registered,"development")
    source=train["sessions"][0]
    source["seed"]=SEEDS["train"][5]
    log=profile.root/"sessions"/source["id"]/"events.jsonl"
    events=[json.loads(line) for line in log.read_text().splitlines()]
    config=next(e for e in events if e["event"]=="configuration")
    config["operator_demonstration"]["seed"]=source["seed"]
    data=("".join(canonical(event)+"\n" for event in events)).encode()
    log.write_bytes(data)
    source["log_sha256"]=sha256(data).hexdigest()
    with pytest.raises(ValueError,match="does not reproduce"):
        fit(profile.root,tmp_path/"artifact",train,dev)
