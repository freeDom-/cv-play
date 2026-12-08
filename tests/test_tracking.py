import json
import pytest
from PIL import Image,ImageDraw

from cvplay.core import Observation
from cvplay.perception import Scene,LocalPerception
from cvplay.tracking import ObjectTracker,analyze_tracking,state_features
from cvplay.storage import Recording


def scene(points,frame=0,confidence=.9):
    return Scene.parse({"objects":[dict(label="piece",point=list(p),area=.04,confidence=confidence,color=[224,32,32])
                                   for p in points]},f"{frame:064x}","multimodal")


def bindings(row):
    return {entry["object"]:entry["id"] for entry in row["bindings"]}


def test_tracking_reordering_and_motion():
    tracker=ObjectTracker()
    a=tracker.update(scene([(.1,.2),(.8,.3)]),0)
    b=tracker.update(scene([(.72,.3),(.18,.2)],1),1)
    assert bindings(a)=={0:1,1:2}
    assert bindings(b)=={0:2,1:1}
    assert b["tracks"][0]["velocity"]==pytest.approx([.08,0])
    assert b["tracks"][0]["identity_kind"]=="associated"
    assert any(r=={"a":2,"relation":"right_of","b":1} for r in b["relationships"])
    assert not b["identity_verified"]
    assert state_features(scene([(.1,.2),(.8,.3)]))==state_features(scene([(.72,.3),(.18,.2)],1))


def test_ambiguous_merge_and_short_occlusion():
    tracker=ObjectTracker()
    tracker.update(scene([(.3,.4),(.5,.4)]),0)
    middle=tracker.update(scene([(.4,.4)],1),1)
    assert not middle["bindings"] and middle["uncertain_objects"]==[0]
    assert all(t["status"]=="unobserved" and t["velocity"] is None for t in middle["tracks"])
    last=tracker.update(scene([(.5,.4),(.3,.4)],2),2)
    assert bindings(last)=={0:2,1:1}
    tracker.update(scene([],3),3)
    tracker.update(scene([],4),4)
    expired=tracker.update(scene([],5),5)
    assert expired["expired_ids"]==[1,2]
    assert bindings(tracker.update(scene([(.3,.4)],6),6))=={0:3}


def test_invalid_scope_time_and_low_confidence():
    tracker=ObjectTracker()
    low=tracker.update(scene([(.1,.2)],confidence=.2),1)
    assert low["uncertain_objects"]==[0] and not low["tracks"]
    with pytest.raises(ValueError):
        tracker.update(scene([],1),0)
    with pytest.raises(ValueError):
        tracker.update(Scene("a"*64,"local-regions",()),1)
    assert tracker.samples==1


def frame(x):
    im=Image.new("RGB",(320,240),"black")
    ImageDraw.Draw(im).rectangle((x,40,x+39,79),fill="red")
    return Observation.from_image(im)


def recording(root):
    rec=Recording(root)
    a,b,c=[rec.frame(frame(x)) for x in (20,40,60)]
    rec.event("initial_observation",frame=a,terminal=False)
    rec.event("action_request",step=0,key="a",before=a)
    rec.event("action_result",step=0,after=b,reward=0,reward_source="native",terminal=False)
    rec.event("temporal_sample",step=0,frame=c)
    rec.event("session_end",terminal=False,steps=1)
    return rec,c


def test_recorded_pixels_and_read_only_cli(tmp_path,capsys):
    from cvplay.cli import main
    rec,name=recording(tmp_path)
    before={p.name:p.read_bytes() for p in rec.path.iterdir()}
    main(["--profile",str(tmp_path),"track-session",rec.id])
    report=json.loads(capsys.readouterr().out)
    assert report["backend"]=="local-regions"
    assert len(report["samples"])>=3
    assert {t["id"] for row in report["samples"] for t in row["tracks"]}=={1}
    assert not report["promotion"] and not report["causal"]
    assert {p.name:p.read_bytes() for p in rec.path.iterdir()}==before
    (rec.path/name).write_bytes(frame(80).png)
    with pytest.raises(ValueError,match="checksum"):
        analyze_tracking(tmp_path,rec.id)


def test_incomplete_and_out_of_order_recordings(tmp_path):
    rec=Recording(tmp_path)
    a=rec.frame(frame(20))
    rec.event("initial_observation",frame=a)
    rec.event("action_request",step=0,key="a",before=a)
    rec.event("session_end")
    with pytest.raises(ValueError,match="completed"):
        analyze_tracking(tmp_path,rec.id)
    with pytest.raises(ValueError):
        analyze_tracking(tmp_path,"../bad")


def test_active_track_budget_reserves_matched_slots(monkeypatch):
    from cvplay import tracking
    monkeypatch.setattr(tracking,"MAX_TRACKS",2)
    tracker=ObjectTracker()
    tracker.update(scene([(.1,.2),(.8,.3)]),0)
    row=tracker.update(scene([(.5,.8),(.1,.2),(.8,.3)],1),1)
    assert row["uncertain_objects"]==[0]
    assert bindings(row)=={1:1,2:2}
    assert len(tracker.tracks)==2
    new=tracker.update(scene([(.1,.2)],2),10)
    assert new["expired_ids"]==[1,2] and bindings(new)=={0:3}


def test_tracking_rejects_bad_totals_and_passive_budget(tmp_path):
    rec=Recording(tmp_path)
    a=rec.frame(frame(20))
    rec.event("initial_observation",frame=a,terminal=False)
    rec.event("session_end",terminal=True,steps=0)
    with pytest.raises(ValueError,match="totals"):
        analyze_tracking(tmp_path,rec.id)
    rec=Recording(tmp_path)
    a=rec.frame(frame(20))
    rec.event("initial_observation",frame=a)
    rec.event("action_request",step=0,key="a",before=a)
    rec.event("action_result",step=0,after=a,terminal=False)
    for _ in range(5):
        rec.event("temporal_sample",step=0,frame=a)
    rec.event("session_end",terminal=False,steps=1)
    with pytest.raises(ValueError,match="passive"):
        analyze_tracking(tmp_path,rec.id)


def test_coarse_clock_preserves_order_without_inventing_velocity():
    tracker=ObjectTracker()
    tracker.update(scene([(.1,.2)]),0)
    row=tracker.update(scene([(.18,.2)],1),0)
    assert bindings(row)=={0:1}
    assert row["tracks"][0]["velocity"] is None
    later=tracker.update(scene([(.26,.2)],2),1)
    assert later["tracks"][0]["velocity"]==pytest.approx([.08,0])
