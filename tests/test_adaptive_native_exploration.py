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
