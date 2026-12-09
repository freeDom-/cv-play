from io import BytesIO

from PIL import Image,ImageDraw
import pytest

from cvplay.actions import ActionCapabilities
from cvplay.core import Observation
from cvplay.semantic_memory import describe
from cvplay import subgoal_mining as mining


def png(color,marker):
    im=Image.new("RGB",(160,120),color)
    ImageDraw.Draw(im).point((0,0),fill=(marker,marker,marker))
    data=BytesIO()
    im.save(data,format="PNG")
    return data.getvalue()


def identity(data):
    d=describe(data)
    return [d["exact"],d["spatial"],d["relational"]]


def episodes(markers):
    result=[]
    for marker in markers:
        a,b,c=[identity(png(color,marker)) for color in ((240,0,0),(0,240,0),(0,0,240))]
        result.append(dict(session=f"{marker:032x}",transitions=[[a,"a",b,0.,False],[b,"s",c,1.,True]]))
    return result


def test_native_supported_patterns_require_independent_contributing_episodes():
    train=episodes([1,2])
    pattern=mining._patterns(train)[0]
    assert len(pattern)==2
    assert mining._pass(mining._stats(train,pattern))
    assert mining._pass(mining._stats(episodes([3,4]),pattern))
    bad=episodes([3,4])
    bad[0]["transitions"][1][3]=-1.
    assert mining._stats(bad,pattern)["failure"]==1
    assert not mining._pass(mining._stats(bad,pattern))
    unknown=episodes([3,4])
    unknown[0]["transitions"].pop()
    assert mining._stats(unknown,pattern)["unknown"]==1
    assert not mining._pass(mining._stats(unknown,pattern))
    assert not mining._patterns(episodes([1]))


def test_guarded_sequence_and_unexpected_native_reward():
    caps=ActionCapabilities(("a","s"))
    pattern=mining._patterns(episodes([1,2]))[0]
    payload=dict(scope=dict(capabilities=caps.describe()),candidates=[dict(pattern=pattern,accepted=True)])
    obs=[Observation(png(color,5),0.) for color in ((240,0,0),(0,240,0),(0,0,240))]
    policy=mining.GuardedPolicy(payload,caps)
    assert policy.decide(obs[0],caps.keys,[],"").action.key=="a"
    history=[dict(before=obs[0].digest,key="a",after=obs[1].digest,reward=0.,reward_source="native")]
    assert policy.decide(obs[1],caps.keys,history,"").action.key=="s"
    failed=mining.GuardedPolicy(payload,caps)
    assert failed.decide(obs[0],caps.keys,[],"").action.key=="a"
    history[0]["reward"]=-1.
    assert failed.decide(obs[1],caps.keys,history,"").action is None
    assert failed.stop=="unexpected-native-transition"


def test_replay_before_any_native_evaluation(tmp_path,monkeypatch):
    from cvplay.reasoning_artifacts import ReasoningArtifacts
    scope=dict(game="stages",capabilities=ActionCapabilities(("a","s","d")).describe())
    data={"training":episodes([1,2]),"development":episodes([3,4])}
    monkeypatch.setattr(mining,"_snapshot",lambda p:(scope,data[p.name],mining.digest(data[p.name])))
    training,development,root=[tmp_path/p for p in ("training","development","artifact")]
    trained=mining.fit(training,development,root)
    assert trained["candidates"][0]["accepted"]
    store=ReasoningArtifacts(root)
    raw=store.load(mining.KIND,trained["artifact"])
    raw["candidates"][0]["accepted"]=False
    ident=store.save(mining.KIND,raw)
    monkeypatch.setattr(mining,"_run",lambda *a,**k:pytest.fail("Premature native evaluation"))
    with pytest.raises(ValueError,match="evidence differs"):
        mining.evaluate(training,development,root,ident,authorize=True)
    data["development"]=episodes([1,4])
    with pytest.raises(ValueError,match="overlap"):
        mining.fit(training,development,tmp_path/"other")


def test_actual_offline_evaluation_is_bounded(tmp_path,monkeypatch):
    from cvplay.demo import DemoGame
    from cvplay.actions import capabilities_for
    scope=dict(game="stages",capabilities=capabilities_for(DemoGame).describe())
    data={"training":episodes([1,2]),"development":episodes([3,4])}
    monkeypatch.setattr(mining,"_snapshot",lambda p:(scope,data[p.name],mining.digest(data[p.name])))
    training,development,root=[tmp_path/p for p in ("training","development","artifact")]
    report=mining.fit(training,development,root)
    result=mining.evaluate(training,development,root,report["artifact"],authorize=True)
    assert len(result["results"])==4
    assert not result["independent_seed_claim"] and not result["promotion"]
    for row in result["results"]:
        assert row["candidate"]["steps"]<=mining.MAX_STEPS
        assert row["random"]["steps"]<=mining.MAX_STEPS
        assert row["candidate"]["initial_frame"]==row["random"]["initial_frame"]


def test_nested_patterns_are_not_ambiguous_but_conflicting_patterns_are():
    caps=ActionCapabilities(("a","s"))
    pattern=mining._patterns(episodes([1,2]))[0]
    # The prefix is not a separately accepted mined subgoal in this fixture;
    # this direct unit test verifies ambiguity logic without a game.
    payload=dict(scope=dict(capabilities=caps.describe()),candidates=[
        dict(pattern=pattern[:1],accepted=True),dict(pattern=pattern,accepted=True)])
    obs=Observation(png((240,0,0),5),0.)
    policy=mining.GuardedPolicy(payload,caps)
    assert policy.decide(obs,caps.keys,[],"").action.key=="a"
    assert policy.active==pattern
    alternative=((pattern[0][0],"s",*pattern[0][2:]),*pattern[1:])
    payload["candidates"].append(dict(pattern=alternative,accepted=True))
    policy=mining.GuardedPolicy(payload,caps)
    assert policy.decide(obs,caps.keys,[],"").action is None
    assert policy.stop=="ambiguous-subgoal"


def test_real_recording_memory_to_subgoal_artifact(tmp_path):
    from cvplay.core import Action,Decision
    from cvplay.demo import DemoGame
    from cvplay.engine import run_episode
    from cvplay.storage import Profile
    from cvplay.semantic_memory import VisualMemory
    # Scripted fixture controls are test data, not a learned agent.
    class Script:
        def __init__(self,wait):
            self.keys=iter(["a"]*wait+["s","d","a"])
        def decide(self,*args):
            return Decision(Action(next(self.keys)),"Scripted test recording")
    profile=Profile(tmp_path/"source")
    profile.bind_environment("stages")
    training=VisualMemory(tmp_path/"training")
    development=VisualMemory(tmp_path/"development")
    for wait in range(4):
        env=DemoGame()
        env.reset(0)
        row=run_episode(env,profile,Script(wait),"Test",learn=True,mode="train",
                        max_steps=8,refresh_unchanged=True)
        assert row.terminal
        memory=training if wait<2 else development
        assert memory.ingest(profile.root,row.session)["imported"]
    root=tmp_path/"artifact"
    report=mining.fit(training.root,development.root,root)
    assert any(c["accepted"] for c in report["candidates"])
    result=mining.evaluate(training.root,development.root,root,report["artifact"],authorize=True)
    assert result["summary"]["candidate"]["positive_terminals"]>=1
    assert not result["independent_seed_claim"] and not result["promotion"]


def test_positive_terminal_can_return_to_same_visual_state():
    data=episodes([1,2])
    for episode in data:
        rows=episode["transitions"]
        rows[-1][2]=rows[0][0]
    assert mining._patterns(data)
    for episode in data:
        episode["transitions"][-1][4]=False
    assert not mining._patterns(data)
