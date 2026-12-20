from dataclasses import replace
from types import SimpleNamespace

import pytest
from PIL import Image,ImageDraw
from cvplay.actions import ExtendedAction
from cvplay.core import Observation,Action
from cvplay.live_revalidation import match_observation


def frames(point):
    im=Image.new("RGB",(200,100),"navy")
    ImageDraw.Draw(im).rectangle((60,30,140,70),fill="green")
    a=Observation.from_image(im)
    im.putpixel(point,(255,255,255))
    return a,Observation.from_image(im)


def test_guarded_menu_edges_are_opt_in_and_exact_inside():
    click=ExtendedAction("click",point=(.5,.5),button="left")
    a,b=frames((1,1))
    assert match_observation(a,b,click) is None
    assert match_observation(a,b,click,guarded=True)=="guarded_edge_drift"
    assert match_observation(a,a,Action("a"))=="exact"
    assert match_observation(a,b,Action("a"),guarded=True) is None
    assert match_observation(a,b,ExtendedAction("click",point=(.01,.5),button="left"),guarded=True) is None
    assert match_observation(a,replace(b,geometry=(0,0,200,100)),click,guarded=True) is None
    a,b=frames((100,50))
    assert match_observation(a,b,click,guarded=True) is None


def test_large_edge_changes_rejected():
    click=ExtendedAction("click",point=(.5,.5),button="left")
    im=Image.new("RGB",(200,100),"navy")
    a=Observation.from_image(im)
    ImageDraw.Draw(im).rectangle((0,0,199,4),fill="white")
    assert match_observation(a,Observation.from_image(im),click,guarded=True) is None


@pytest.mark.parametrize("capture_seconds,stop,insufficient", [
    (.01, "insufficient time for model request", 1),
    (.21, "deadline", 0),
])
def test_explicit_wait_budget_does_not_start_late_request(tmp_path, monkeypatch, capture_seconds,
                                                          stop, insufficient):
    from test_hybrid import Game
    from cvplay import hybrid
    from cvplay.storage import Recording

    # A busy runner can cross the overall deadline before it sees the first
    # frame. Use a scheduler clock to exercise both no-request reasons.
    now = 12.0
    monkeypatch.setattr(hybrid, "time", SimpleNamespace(monotonic=lambda: now))

    class Captured(Game):
        def observe(self):
            nonlocal now
            now += capture_seconds
            return replace(super().observe(), captured_at=now)

    def forbidden(*args):
        raise AssertionError("late model request")

    report = hybrid.run_hybrid(Captured(), (), forbidden, seconds=.2, max_requests=1, model_history=True,
                               request_window_ms=1000, recording=Recording(tmp_path))
    assert report["stop"] == stop
    assert report["reasoning_requests"] == 0 and report["insufficient_time"] == insufficient


@pytest.mark.parametrize("policy,changed_point,expected",[
    ("exact",(1,1),0),
    ("guarded_menu_edges",(1,1),1),
    ("guarded_menu_edges",(100,50),0),
])
def test_scheduler_guarded_menu_dispatch_uses_fresh_recapture(tmp_path,policy,changed_point,expected):
    import time
    from cvplay.actions import ActionCapabilities
    from cvplay.core import Outcome
    from cvplay.hybrid import run_hybrid
    from cvplay.storage import Recording
    class Animating:
        allowed_keys=()
        action_capabilities=ActionCapabilities((),("click",),("left",))
        def __init__(self):
            self.captures=0
            self.actions=[]
        def observe(self):
            self.captures+=1
            image=Image.new("RGB",(200,100),"navy")
            ImageDraw.Draw(image).rectangle((60,30,140,70),fill="green")
            if self.captures>1:
                image.putpixel(changed_point,(255,255,255))
            return Observation.from_image(image)
        def act(self,action):
            self.actions.append(action)
            return Outcome()
        def close(self):
            pass
    env=Animating()
    click=ExtendedAction("click",point=(.5,.5),button="left")
    def decide(obs,history):
        time.sleep(.08)
        return click
    report=run_hybrid(env,(),decide,seconds=2,interval_ms=10,max_actions=1,max_requests=1,
        max_age_ms=1000,max_reasoning_age_ms=1000,model_history=True,stop_on_abstain=True,
        revalidation=policy,recording=Recording(tmp_path))
    assert report["reasoning_actions"]==expected and len(env.actions)==expected
    if expected:
        assert report["revalidated"]=={"guarded_edge_drift":1}
        assert env.captures>=3
    else:
        assert report["stale_reasons"]["visual_change"]>=1
        assert not report["revalidated"]


def test_dialog_requires_unchanged_panel_and_interior_left_click():
    im = Image.new("RGB",(400,240),"navy")
    draw = ImageDraw.Draw(im)
    draw.rectangle((80,60,319,179),fill="white")
    draw.rectangle((218,132,260,158),fill="green")
    a = Observation.from_image(im)
    draw.rectangle((10,80,30,110),fill="gold")
    b = Observation.from_image(im)
    click = ExtendedAction("click",point=(.6,.6),button="left")
    assert match_observation(a,b,click) is None
    assert match_observation(a,b,click,guarded=True) is None
    assert match_observation(a,b,click,dialog=True) == "guarded_dialog"
    for other in (Action("a"),replace(click,button="right"),replace(click,point=(.2,.5))):
        assert match_observation(a,b,other,dialog=True) is None
    assert match_observation(a,replace(b,geometry=(0,0,400,240)),click,dialog=True) is None
    im.putpixel((97,78),(0,0,0))
    assert match_observation(a,Observation.from_image(im),click,dialog=True) is None
    draw.rectangle((0,0,399,12),fill="white")
    im.putpixel((97,78),(255,255,255))
    assert match_observation(a,Observation.from_image(im),click,dialog=True) is None
    assert match_observation(*frames((2,2)),click,dialog=True) is None
