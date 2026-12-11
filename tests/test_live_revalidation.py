from dataclasses import replace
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


def test_explicit_wait_budget_does_not_start_late_request(tmp_path):
    from test_hybrid import Game
    from cvplay.hybrid import run_hybrid
    from cvplay.storage import Recording
    def forbidden(*args):
        raise AssertionError("late model request")
    report=run_hybrid(Game(),(),forbidden,seconds=.2,max_requests=1,model_history=True,
                      request_window_ms=1000,recording=Recording(tmp_path))
    assert report["stop"]=="insufficient time for model request"
    assert report["reasoning_requests"]==0 and report["insufficient_time"]==1
