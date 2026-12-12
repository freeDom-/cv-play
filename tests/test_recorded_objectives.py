from contextlib import closing
from hashlib import sha256
import json

from PIL import Image, ImageDraw
import pytest

from cvplay.actions import ActionCapabilities
from cvplay.core import Observation
from cvplay.recorded_objectives import fit, scan, validate, parse_manifest, load_manifest
from cvplay.reasoning_artifacts import ReasoningArtifacts
from cvplay.storage import Recording, canonical


def recording(root, marker, *, reversed_labels=False, unknown=False):
    rec = Recording(root)
    rec.event("configuration", action_capabilities=ActionCapabilities(("a",)).describe())
    labels = []
    for i in range(8):
        def observation(after):
            image = Image.new("RGB", (160, 120), (24, 24, 24))
            image.putpixel((0, 0), (marker, i, 1 + int(after)))
            if after and i % 2 == 0:
                ImageDraw.Draw(image).rectangle((50, 40, 89, 79), fill=(240, 32, 32))
            return Observation.from_image(image)
        a,b = observation(False),observation(True)
        if i == 0:
            rec.event("initial_observation", frame=rec.frame(a), terminal=False)
        rec.event("action_request", step=i, key="a", before=rec.frame(a))
        rec.event("action_result", step=i, after=rec.frame(b), reward=None,
                  reward_source="native", terminal=False)
        if not unknown:
            labels.append(dict(step=i,progress=(i%2==0) != reversed_labels,
                               failure=None,terminal=None))
    rec.event("session_end", steps=8, terminal=False, reward=None)
    digest=sha256((rec.path/"events.jsonl").read_bytes()).hexdigest()
    return dict(schema_version=1, game="operator-game", sessions=[dict(id=rec.id,log_sha256=digest,labels=labels)])


def test_scan_and_independent_operator_validation(tmp_path):
    root = tmp_path/"source"
    train, dev, holdout = [recording(root,m) for m in (1,2,3)]
    result=scan(root,[train["sessions"][0]["id"]])
    assert result["hypotheses"] and not result["direction_known"]
    assert len(result["annotation_steps"])==8
    report=fit(root,tmp_path/"artifact",train,dev)
    assert report["objectives"][0]["accepted"]
    assert not report["holdout_evaluated"] and not report["native_authority"]
    assert report["objectives"][1]["training_labels"]==0
    evaluated=validate(root,tmp_path/"artifact",report["artifact"],holdout)
    assert evaluated["results"][0]["validated"]
    assert not evaluated["results"][1]["validated"]
    assert not evaluated["promotion"] and evaluated["label_source"]=="operator_annotation"
    wrong=recording(root,4,reversed_labels=True)
    rejected=validate(root,tmp_path/"artifact",report["artifact"],wrong)
    assert not rejected["results"][0]["validated"]
    assert rejected["results"][0]["cue"]==evaluated["results"][0]["cue"]


def test_unknown_and_overlap_are_not_negative_labels(tmp_path):
    root=tmp_path/"source"
    train=recording(root,1,unknown=True)
    dev=recording(root,2)
    result=fit(root,tmp_path/"artifact",train,dev)
    assert not any(row["accepted"] for row in result["objectives"])
    assert result["objectives"][0]["training_labels"]==0
    with pytest.raises(ValueError,match="overlap"):
        fit(root,tmp_path/"bad",train,train)
    duplicate=recording(root,1)
    with pytest.raises(ValueError,match="overlap"):
        fit(root,tmp_path/"bad",train,duplicate)


def test_tampered_frozen_report_rejected_before_holdout(tmp_path,monkeypatch):
    from cvplay import recorded_objectives as objectives
    root=tmp_path/"source"
    train,dev,holdout=[recording(root,m) for m in (1,2,3)]
    output=tmp_path/"artifact"
    result=fit(root,output,train,dev)
    store=ReasoningArtifacts(output)
    payload=store.load(objectives.KIND,result["artifact"])
    payload["objectives"][0]["accepted"]=False
    ident=store.save(objectives.KIND,payload)
    original=objectives._dataset
    def guarded(source,sessions):
        assert sessions!=holdout["sessions"]
        return original(source,sessions)
    monkeypatch.setattr(objectives,"_dataset",guarded)
    with pytest.raises(ValueError,match="evidence differs"):
        validate(root,output,ident,holdout)


def test_invalid_annotations_and_recording(tmp_path):
    root=tmp_path/"source"
    train=recording(root,1)
    row=train["sessions"][0]["labels"][0]
    row["progress"]=1
    with pytest.raises(ValueError,match="annotation"):
        parse_manifest(train)
    row["progress"]=True
    row["failure"]=True
    with pytest.raises(ValueError,match="annotation"):
        parse_manifest(train)
    manifest=tmp_path/"duplicate.json"
    manifest.write_text('{"schema_version":1,"schema_version":1}',encoding="utf-8")
    with pytest.raises(ValueError,match="Duplicate"):
        load_manifest(manifest)
    path=root/"sessions"/train["sessions"][0]["id"]
    next(path.glob("*.png")).write_bytes(b"bad")
    with pytest.raises(ValueError,match="checksum"):
        scan(root,[train["sessions"][0]["id"]])


def test_cli_scan(tmp_path,capsys):
    from cvplay.cli import main
    train=recording(tmp_path,1)
    main(["--profile",str(tmp_path),"visual-objective-scan","--sessions",train["sessions"][0]["id"]])
    report=json.loads(capsys.readouterr().out)
    assert report["hypotheses"] and not report["native_authority"]


def test_annotation_pinned_to_original_recording(tmp_path):
    root=tmp_path/"source"
    train,dev=[recording(root,m) for m in (1,2)]
    train["sessions"][0]["log_sha256"]="0"*64
    with pytest.raises(ValueError,match="checksum differs"):
        fit(root,tmp_path/"artifact",train,dev)


def test_scan_actual_engine_recording(tmp_path):
    from cvplay.algorithms import create_algorithm
    from cvplay.demo import DemoGame
    from cvplay.engine import run_episode
    from cvplay.storage import Profile
    profile=Profile(tmp_path)
    result=run_episode(DemoGame(),profile,create_algorithm("adaptive-v1"),"Explore",
                       learn=True,mode="train",max_steps=4)
    report=scan(tmp_path,[result.session])
    assert report["dataset"]["samples"]==result.steps
    assert not report["native_authority"]
    assert report["dataset"]["recordings"][0]["log_sha256"]==sha256(
        (tmp_path/"sessions"/result.session/"events.jsonl").read_bytes()).hexdigest()


def test_holdout_manifest_not_read_before_replay(tmp_path,monkeypatch):
    from cvplay import recorded_objectives as objectives
    root=tmp_path/"source"
    train,dev=[recording(root,m) for m in (1,2)]
    output=tmp_path/"artifact"
    result=fit(root,output,train,dev)
    store=ReasoningArtifacts(output)
    payload=store.load(objectives.KIND,result["artifact"])
    payload["game"]="tampered"
    bad=store.save(objectives.KIND,payload)
    monkeypatch.setattr(objectives,"load_manifest",lambda path:pytest.fail("Premature holdout manifest access"))
    with pytest.raises(ValueError,match="evidence differs"):
        validate(root,output,bad,tmp_path/"holdout.json")


def test_scan_versioned_live_recording_context(tmp_path):
    root=tmp_path/"source"
    manifest=recording(root,1)
    ident=manifest["sessions"][0]["id"]
    path=root/"sessions"/ident/"events.jsonl"
    events=[json.loads(line) for line in path.read_text().splitlines()]
    context=dict(event="session_context",elapsed=events[1]["elapsed"],schema_version=2,
                 environment="windows",target_window={"hwnd":"1","tid":2,"pid":3})
    target=dict(event="native_target",elapsed=events[1]["elapsed"],target_window=context["target_window"])
    events[1:1]=[context,target]
    path.write_text("".join(canonical(e)+"\\n" for e in events).replace("\\n","\n"),encoding="utf-8")
    result=scan(root,[ident])
    assert result["dataset"]["samples"]==8 and not result["native_authority"]
    events.insert(-1,dict(event="action_skipped",elapsed=events[-1]["elapsed"],step=8))
    path.write_text("".join(canonical(e)+"\\n" for e in events).replace("\\n","\n"),encoding="utf-8")
    with pytest.raises(ValueError,match="complete"):
        scan(root,[ident])
