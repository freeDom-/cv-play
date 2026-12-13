from PIL import Image
import pytest
from cvplay.actions import ActionCapabilities,ExtendedAction
from cvplay.core import Observation,Action
from cvplay.visual_exploration import VisualExplorer


def test_adaptive_exploration_covers_all_five_taps_before_stagnation():
    caps=ActionCapabilities(("w","a","s","d","space"))
    obs=Observation.from_image(Image.new("RGB",(80,60),"red"))
    policy=VisualExplorer(caps,adaptive=True)
    for key in caps.keys:
        action=policy.propose(obs,caps)
        assert action==Action(key)
        policy.observe(obs,action,obs)
    assert policy.propose(obs,caps) is None
    assert policy.report()["stop_reason"]=="visual stagnation after scoped taps"
    assert policy.report()["coarse_state_changes"]==0


def test_authorized_holds_are_only_used_after_all_taps():
    caps=ActionCapabilities(("w","space"),("hold",))
    obs=Observation.from_image(Image.new("RGB",(80,60),"blue"))
    policy=VisualExplorer(caps,adaptive=True,stagnation_limit=6)
    actions=[]
    while (action:=policy.propose(obs,caps)) is not None:
        caps.authorize(action)
        actions.append(action)
        policy.observe(obs,action,obs)
    assert actions[:2]==[Action("w"),Action("space")]
    assert len(actions)==8 and len(set(actions))==8
    assert all(isinstance(a,ExtendedAction) and a.kind=="hold" for a in actions[2:])
    assert not policy.report()["promotion"]


def test_adaptive_scope_does_not_expand_to_pointer_or_chords():
    for caps in (ActionCapabilities((),("click",),("left",)),ActionCapabilities(("a","b"),("chord",))):
        with pytest.raises(ValueError,match="adaptive|Adaptive"):
            VisualExplorer(caps,adaptive=True)


def test_unchanged_hold_threshold_has_effect():
    caps=ActionCapabilities(("a","b"),("hold",))
    obs=Observation.from_image(Image.new("RGB",(80,60),"red"))
    policy=VisualExplorer(caps,adaptive=True,stagnation_limit=1)
    for _ in range(3):
        action=policy.propose(obs,caps)
        assert action is not None
        policy.observe(obs,action,obs)
    assert policy.propose(obs,caps) is None
    assert policy.report()["stop_reason"]=="visual stagnation after authorized holds"
    assert policy.report()["unchanged_holds"]==1


def moving_frame(x, y):
    from PIL import ImageDraw
    image=Image.new("RGB",(960,720),(35,29,42))
    ImageDraw.Draw(image).rectangle((x,y,x+30,y+30),fill="white")
    return Observation.from_image(image)


def test_native_exploration_pursues_productive_tap_then_varies():
    caps=ActionCapabilities(("w","a","s","d","space"))
    policy=VisualExplorer(caps,adaptive=True)
    before=moving_frame(400,400)
    for y in (360,320,280):
        action=policy.propose(before,caps)
        assert action==Action("w")
        after=moving_frame(400,y)
        policy.observe(before,action,after)
        before=after
    assert policy.propose(before,caps)==Action("a")
    assert policy.report()["productive_taps"]==3
    assert policy.report()["productive_repeats"]==2


def test_native_exploration_stops_repeating_blocked_tap():
    caps=ActionCapabilities(("w","a","s","d"))
    policy=VisualExplorer(caps,adaptive=True)
    before=moving_frame(400,400)
    after=moving_frame(400,360)
    policy.observe(before,policy.propose(before,caps),after)
    assert policy.propose(after,caps)==Action("w")
    policy.observe(after,Action("w"),after)
    assert policy.propose(after,caps)==Action("a")
    assert policy.report()["consecutive_unchanged"]==1


def test_native_exploration_defers_inverse_but_does_not_forbid_it():
    caps=ActionCapabilities(("w","s","a"))
    policy=VisualExplorer(caps,adaptive=True)
    before=moving_frame(400,400)
    after=moving_frame(400,360)
    policy.observe(before,policy.propose(before,caps),after)
    # A previous observation says this same action already ran at this state.
    policy.visits[policy.state(after),"w"]=1
    assert policy.propose(after,caps)==Action("a")
    policy.observe(after,Action("a"),after)
    assert policy.propose(after,caps)==Action("s")
