from dataclasses import replace
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from cvplay.actions import ActionCapabilities, ExtendedAction
from cvplay.core import Observation, Outcome
from cvplay.hybrid import run_hybrid
from cvplay.live_revalidation import match_observation, turn_bounds
from cvplay.models import OpenAIModel
from cvplay.storage import Recording


BOX = (.7,.8,.95,.95)
CLICK = ExtendedAction("click", point=(.82,.88), button="left")
CAPS = ActionCapabilities((),("click",),("left",))


def frame(turn=0, tick=0):
    im = Image.new("RGB",(200,120),"navy")
    draw = ImageDraw.Draw(im)
    draw.rectangle((140,96,189,113),fill="green")
    draw.text((145,96),str(turn),fill="white")
    im.putpixel((12,8),(tick,0,0))
    return Observation.from_image(im)


def test_turn_guard_checks_scope_even_on_exact_frame():
    a,b = frame(),frame(tick=1)
    assert match_observation(a,b,CLICK) is None
    assert match_observation(a,b,CLICK,turn_region=BOX) == "guarded_turn"
    assert match_observation(a,frame(turn=1),CLICK,turn_region=BOX) is None
    assert match_observation(a,replace(b,geometry=(0,0,200,120)),CLICK,turn_region=BOX) is None
    for other in (replace(CLICK,point=(.5,.5)),replace(CLICK,button="right")):
        assert match_observation(a,a,other,turn_region=BOX) is None
    for invalid in (None,(0,0,1,1),(.4,.1,.5,.5),(.1,.2,.11,.21)):
        with pytest.raises(ValueError):
            turn_bounds(invalid)


@pytest.mark.parametrize("advance,expected",[(True,3),(False,1)])
def test_turn_loop_ignores_background_but_stops_on_unchanged_control(tmp_path,advance,expected):
    class Game:
        action_capabilities = CAPS
        allowed_keys = ()
        clicks = tick = 0

        def observe(self):
            self.tick += 1
            return frame(self.clicks if advance else 0,self.tick%255)

        def act(self,action):
            assert action == CLICK
            self.clicks += 1
            return Outcome()

        def close(self):
            pass

    game = Game()
    report = run_hybrid(game,(),lambda obs,history: CLICK,seconds=4,interval_ms=10,
                        recording=Recording(tmp_path),model_history=True,stop_on_abstain=True,
                        revalidation="guarded_turn",turn_region=BOX,max_age_ms=1000,
                        max_actions=3,max_requests=3)
    assert game.clicks == report["actions"] == expected
    assert report["revalidated"] == {"guarded_turn":expected}
    if not advance:
        assert report["stop"] == "turn control unchanged"


def test_turn_decision_preserves_model_coordinates(monkeypatch):
    model=OpenAIModel("http://127.0.0.1:8080/v1","test")
    chat=Mock(return_value={"action":{"kind":"click","button":"left","point":[.82,.88]}})
    monkeypatch.setattr(model,"_chat",chat)
    assert model.decide_turn(frame(),CAPS,[{}],BOX).action == CLICK
    assert chat.call_args.args[1]["previous_turn_actions"] == 1


def test_dashboard_turn_authorization(tmp_path,monkeypatch):
    from cvplay import app_live
    from cvplay.app_service import Application
    from threading import Event
    called=Event()
    options={}
    def native(profile,hwnd,caps,skills,**kwargs):
        options.update(kwargs)
        called.set()
        return dict(actions=0,stop="model abstained")
    monkeypatch.setattr(app_live,"supported",lambda:True)
    monkeypatch.setattr(app_live,"FOCUS_DELAY",0)
    monkeypatch.setattr(app_live,"window_identity",lambda hwnd:(12,34))
    monkeypatch.setattr(app_live,"run_native_hybrid",native)
    app=Application(tmp_path,enable_native=True)
    try:
        p=app.profiles.create(dict(label="Test",game="windows",
                              capabilities=dict(keys=[],extended=["click"],buttons=["left"])))
        target=app.profiles.configure(p["id"],dict(endpoint="http://127.0.0.1:8080/v1",model="test"))["model"]
        body=dict(profile=p["id"],mode="model",model_intent="turns",turn_region=list(BOX),
                  seconds=90,window=dict(hwnd="5",tid=12,pid=34),authorize=True,catalog=[],
                  authorize_model=True,max_requests=3,model_target=target,
                  reasoning_options=dict(timeout=25,revalidation="guarded_turn"))
        for changes in (dict(turn_region=None),dict(max_requests=4),dict(model_intent="play"),
                        dict(capture_region=list(BOX)),dict(authorize_model=False),
                        dict(reasoning_options=dict(timeout=25,revalidation="exact"))):
            with pytest.raises(ValueError):
                app.live.start(body|changes)
        assert not called.is_set()
        app.live.start(body)
        assert called.wait(5)
        assert options["turn_region"]==BOX
        assert options["max_actions"]==options["max_requests"]==3
        assert options["revalidation"]=="guarded_turn"
    finally:
        app.close()


def test_fast_capture_preserves_pixels_and_default_digest():
    from io import BytesIO
    im=Image.new("RGB",(200,120),"navy")
    ImageDraw.Draw(im).rectangle((17,30,99,66),fill="orange")
    default=BytesIO()
    im.save(default,format="PNG")
    assert Observation.from_image(im).png == default.getvalue()
    fast=Observation.from_image(im,fast_png=True)
    with Image.open(BytesIO(fast.png)) as decoded:
        assert decoded.tobytes() == im.tobytes()


def test_turn_guard_rejects_margin_and_excess_motion():
    from io import BytesIO
    a = frame()
    for box in ((139,100,139,100),(0,0,199,6)):
        with Image.open(BytesIO(a.png)) as im:
            ImageDraw.Draw(im).rectangle(box,fill="red")
            b = Observation.from_image(im)
        assert match_observation(a,b,CLICK,turn_region=BOX) is None
