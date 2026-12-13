import pytest
from PIL import Image
from cvplay.actions import ActionCapabilities,ExtendedAction
from cvplay.core import Action,Observation
from cvplay.mixed_live_actions import mixed_candidates,validate_mixed_rule,keyboard_rule
from cvplay.live_learning import candidates
from cvplay.moving import MovingPuzzle
from cvplay.discovery import DURATIONS


def test_pointer_only_preserves_legacy_candidates():
    env=MovingPuzzle()
    obs=env.observe()
    caps=env.action_capabilities
    pool,report=mixed_candidates(obs,caps)
    assert pool==candidates(obs,caps)[1]
    assert report["keyboard_candidates"]==0


def test_uniform_frame_allows_scoped_keyboard_but_no_pointer_guess():
    obs=Observation.from_image(Image.new("RGB",(320,240),"black"))
    caps=ActionCapabilities(("a","b"),("click","hold","drag"),("left",))
    pool,report=mixed_candidates(obs,caps)
    assert len(pool)==2*(1+len(DURATIONS))
    assert report["pointer"]["reason_code"]=="no_visible_region"
    assert len({key for key,action in pool})==len(pool)
    assert {action for _,action in pool if isinstance(action,Action)}=={Action("a"),Action("b")}
    assert {action.duration_ms for _,action in pool if isinstance(action,ExtendedAction)}==set(DURATIONS)
    for rule,action in pool:
        assert validate_mixed_rule(rule,caps)==action
        caps.authorize(action)


def test_keyboard_rules_fail_closed_for_scope_and_duration():
    caps=ActionCapabilities(("a",),("hold",))
    for action in (Action("b"),ExtendedAction("hold",keys=("b",),duration_ms=250),
                   ExtendedAction("hold",keys=("a",),duration_ms=33)):
        with pytest.raises(ValueError):
            validate_mixed_rule(keyboard_rule(action),caps)
    with pytest.raises(ValueError):
        validate_mixed_rule(keyboard_rule(Action("a"))+" ",caps)
