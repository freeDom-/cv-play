from hashlib import sha256
from PIL import Image, ImageDraw
import pytest

from cvplay.actions import ActionCapabilities
from cvplay.core import Observation
from cvplay.storage import Recording
from cvplay.visual_lifecycle import fit, validate, predict, PHASES, parse_manifest


def recording(root, marker, *, wrong_restart=False):
    rec=Recording(root)
    rec.event("configuration",action_capabilities=ActionCapabilities(("a","s")).describe())
    colors=dict(menu=(240,32,32),playing=(32,224,32),paused=(32,32,224),ended=(224,224,32))
    labels=[]
    for i,phase in enumerate(PHASES*4):
        after="playing" if phase!="playing" else "ended"
        if wrong_restart and phase=="ended":
            after="ended"
        def obs(label,side):
            image=Image.new("RGB",(160,120),(24,24,24))
            image.putpixel((0,0),(marker,i,side))
            ImageDraw.Draw(image).rectangle((50,40,89,79),fill=colors[label])
            return Observation.from_image(image)
        a,b=obs(phase,1),obs(after,2)
        if i==0:
            rec.event("initial_observation",frame=rec.frame(a),terminal=False)
        rec.event("action_request",step=i,key="s" if phase=="playing" else "a",before=rec.frame(a))
        rec.event("action_result",step=i,after=rec.frame(b),reward=None,terminal=False,reward_source="native")
        labels.append(dict(step=i,before=phase,after=after))
    rec.event("session_end",steps=len(labels),terminal=False)
    digest=sha256((rec.path/"events.jsonl").read_bytes()).hexdigest()
    return dict(schema_version=1,game="test-game",sessions=[dict(id=rec.id,log_sha256=digest,labels=labels)])


def split(root, marker, **kwargs):
    a,b=recording(root,marker,**kwargs),recording(root,marker+1,**kwargs)
    return dict(a,sessions=a["sessions"]+b["sessions"])


def test_lifecycle_fit_and_independent_restart_validation(tmp_path):
    source=tmp_path/"source"
    train,dev,holdout=[split(source,m) for m in (1,3,5)]
    report=fit(source,tmp_path/"artifact",train,dev)
    assert all(report["development_gates"].values())
    assert len(report["actions"])==3 and all(a["accepted"] for a in report["actions"])
    assert not report["action_authority"] and not report["holdout_evaluated"]
    result=validate(source,tmp_path/"artifact",report["artifact"],holdout)
    assert all(result["validated_phases"].values())
    assert all(a["validated"] for a in result["actions"])
    assert not result["native_authority"] and not result["promotion"]
    rejected=validate(source,tmp_path/"artifact",report["artifact"],split(source,7,wrong_restart=True))
    assert not next(a for a in rejected["actions"] if a["from_phase"]=="ended")["validated"]


def test_unknown_and_ambiguous_screen_abstain():
    features=(("region",(240,48,48),1),)
    prototypes={phase:[] for phase in PHASES}
    prototypes["menu"]=[features]
    assert predict(features,prototypes)["phase"]=="menu"
    prototypes["ended"]=[features]
    assert predict(features,prototypes)["phase"] is None
    assert predict((),prototypes)["phase"] is None


def test_manifest_and_split_validation(tmp_path):
    source=tmp_path/"source"
    train=recording(source,1)
    with pytest.raises(ValueError,match="overlap"):
        fit(source,tmp_path/"artifact",train,train)
    duplicate=recording(source,1)
    with pytest.raises(ValueError,match="overlap"):
        fit(source,tmp_path/"artifact",train,duplicate)
    train["sessions"][0]["labels"][0]["before"]="guessed"
    with pytest.raises(ValueError,match="annotation"):
        parse_manifest(train)


def test_no_holdout_manifest_read_before_frozen_replay(tmp_path,monkeypatch):
    from cvplay import visual_lifecycle as lifecycle
    from cvplay.reasoning_artifacts import ReasoningArtifacts
    source=tmp_path/"source"
    train,dev=[recording(source,m) for m in (1,2)]
    root=tmp_path/"artifact"
    report=fit(source,root,train,dev)
    store=ReasoningArtifacts(root)
    payload=store.load(lifecycle.KIND,report["artifact"])
    payload["development_gates"]["menu"]=False
    ident=store.save(lifecycle.KIND,payload)
    monkeypatch.setattr(lifecycle,"load_manifest",lambda p:pytest.fail("Premature holdout access"))
    with pytest.raises(ValueError,match="evidence differs"):
        validate(source,root,ident,tmp_path/"holdout.json")


def test_unknown_restart_outcome_blocks_validation(tmp_path):
    source=tmp_path/"source"
    train,dev,holdout=[split(source,m) for m in (1,3,5)]
    # Unknown does not become a negative label but prevents a claim that every
    # observed restart attempt succeeded.
    holdout["sessions"][0]["labels"][3]["after"]=None
    report=fit(source,tmp_path/"artifact",train,dev)
    result=validate(source,tmp_path/"artifact",report["artifact"],holdout)
    restart=next(a for a in result["actions"] if a["from_phase"]=="ended")
    assert restart["holdout"]["unknown"]==1
    assert restart["holdout"]["failures"]==0 and not restart["validated"]


def test_single_session_cannot_validate_restart(tmp_path):
    source=tmp_path/"source"
    train,dev=[recording(source,m) for m in (1,2)]
    report=fit(source,tmp_path/"artifact",train,dev)
    assert all(report["development_gates"].values())
    assert not any(a["accepted"] for a in report["actions"])
