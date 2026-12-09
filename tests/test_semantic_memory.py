import json
from contextlib import closing
from io import BytesIO

from PIL import Image,ImageDraw
import pytest

from cvplay.algorithms import create_algorithm
from cvplay.demo import DemoGame
from cvplay.engine import run_episode
from cvplay.semantic_memory import VisualMemory,describe
from cvplay.storage import Profile


def episode(profile,*,seed=1,learn=True):
    env=DemoGame()
    env.reset(seed)
    return run_episode(env,profile,create_algorithm("key-v1"),"Explore",
                       learn=learn,mode="train" if learn else "evaluate",
                       max_steps=8,refresh_unchanged=True)


def test_persistent_native_import_and_read_only_query(tmp_path):
    profile=Profile(tmp_path/"source")
    profile.bind_environment("stages")
    training=episode(profile)
    root=tmp_path/"memory"
    memory=VisualMemory(root)
    assert memory.ingest(profile.root,training.session)["imported"]
    assert not memory.ingest(profile.root,training.session)["imported"]
    status=VisualMemory(root).status()
    assert status["episodes"]==1 and status["transitions"]==training.steps
    path=profile.root/"sessions"/training.session
    events=[json.loads(line) for line in (path/"events.jsonl").read_text().splitlines()]
    before=next(e["before"] for e in events if e["event"]=="action_request")
    report=memory.query((path/before).read_bytes(),representation="exact")
    assert report["candidates"]
    assert not report["native_authority"] and not report["action_authority"]
    assert memory.status()==status
    evaluated=episode(profile,learn=False)
    with pytest.raises(ValueError,match="training"):
        memory.ingest(profile.root,evaluated.session)
    assert memory.status()==status


def test_corrupt_source_or_store_rejected(tmp_path):
    profile=Profile(tmp_path/"source")
    profile.bind_environment("stages")
    training=episode(profile)
    memory=VisualMemory(tmp_path/"memory")
    memory.ingest(profile.root,training.session)
    path=profile.root/"sessions"/training.session
    next(path.glob("*.png")).write_bytes(b"bad")
    with pytest.raises(ValueError,match="checksum"):
        memory.ingest(profile.root,training.session)
    with closing(memory._connect(True)) as db,db:
        db.execute("UPDATE episodes SET data='{}'")
    with pytest.raises(ValueError,match="checksum"):
        memory.status()


def test_separate_destination_and_budget(tmp_path,monkeypatch):
    from cvplay import semantic_memory as sm
    profile=Profile(tmp_path/"source")
    profile.bind_environment("stages")
    training=episode(profile)
    with pytest.raises(ValueError,match="separate"):
        VisualMemory(profile.root/"nested").ingest(profile.root,training.session)
    memory=VisualMemory(tmp_path/"memory")
    monkeypatch.setattr(sm,"MAX_TRANSITIONS",0)
    with pytest.raises(ValueError,match="capacity"):
        memory.ingest(profile.root,training.session)


def test_relational_translation_and_spatial_distinction():
    def png(offset):
        image=Image.new("RGB",(160,120),(16,16,16))
        draw=ImageDraw.Draw(image)
        draw.rectangle((20+offset,20,39+offset,39),fill=(240,32,32))
        draw.rectangle((60+offset,60,79+offset,79),fill=(32,224,32))
        data=BytesIO()
        image.save(data,format="PNG")
        return data.getvalue()
    a,b=describe(png(0)),describe(png(40))
    assert a["exact"]!=b["exact"] and a["spatial"]!=b["spatial"]
    assert a["relational"]==b["relational"]
    assert a["descriptor"]==b["descriptor"]


def test_identical_trajectory_deduplicates_across_sessions(tmp_path,monkeypatch):
    from cvplay import semantic_memory as sm
    profile=Profile(tmp_path/"source")
    profile.bind_environment("stages")
    training=episode(profile)
    scope,payload=sm._entry(profile.root,training.session)
    memory=VisualMemory(tmp_path/"memory")
    assert memory.ingest(profile.root,training.session)["imported"]
    other="b"*32
    monkeypatch.setattr(sm,"_entry",lambda source,session:(scope,dict(payload,session=other)))
    assert memory.ingest(profile.root,other)["reason"]=="duplicate-trajectory"
    assert memory.status()["episodes"]==1


def test_native_feedback_rejects_proxy_and_unknown_before_import(tmp_path,monkeypatch):
    from dataclasses import replace
    from cvplay import semantic_memory as sm
    profile=Profile(tmp_path/"source")
    profile.bind_environment("stages")
    training=episode(profile)
    original=sm._episode
    scope,rows,size=original(profile,training.session)
    for invalid in (replace(rows[0],reward_source="visual_proxy"),replace(rows[0],reward=None)):
        monkeypatch.setattr(sm,"_episode",lambda source,session:(scope,[invalid,*rows[1:]],size))
        root=tmp_path/"memory"
        with pytest.raises(ValueError,match="native"):
            VisualMemory(root).ingest(profile.root,training.session)
        assert not root.exists()


def test_read_only_source_evidence_remains_unchanged(tmp_path):
    profile=Profile(tmp_path/"source")
    profile.bind_environment("stages")
    training=episode(profile)
    with closing(profile.connect()) as db:
        before=db.execute("SELECT * FROM evidence ORDER BY session,step").fetchall()
    memory=VisualMemory(tmp_path/"memory")
    memory.ingest(profile.root,training.session)
    with closing(profile.connect()) as db:
        assert db.execute("SELECT * FROM evidence ORDER BY session,step").fetchall()==before
