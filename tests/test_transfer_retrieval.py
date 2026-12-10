import json
from contextlib import closing

import pytest

from cvplay.algorithms import create_algorithm
from cvplay.demo import DemoGame
from cvplay.engine import run_episode
from cvplay.semantic_memory import VisualMemory
from cvplay.storage import Profile
from cvplay.transfer_retrieval import retrieve


def source(tmp_path):
    profile=Profile(tmp_path/"source")
    profile.bind_environment("stages")
    env=DemoGame()
    env.reset(1)
    result=run_episode(env,profile,create_algorithm("key-v1"),"Explore",
                       learn=True,mode="train",max_steps=8,refresh_unchanged=True)
    directory=profile.root/"sessions"/result.session
    events=[json.loads(line) for line in (directory/"events.jsonl").read_text().splitlines()]
    png=(directory/next(e["before"] for e in events if e["event"]=="action_request")).read_bytes()
    memory=VisualMemory(tmp_path/"memory")
    memory.ingest(profile.root,result.session)
    return profile,result,png,memory


def test_retrieval_is_read_only_scoped_and_abstains(tmp_path):
    profile,result,png,memory=source(tmp_path)
    before=memory.status()
    report=retrieve(png,"platformer",[memory.root])
    assert report["sources"][0]["eligible"]
    assert report["candidates"] and report["candidates"][0]["match"]=="exact"
    assert report["candidates"][0]["provenance"][0]["session"]==result.session
    assert report["candidates"][0]["status"] in (
        "insufficient-distinct-trajectories","conflicting-source-outcomes")
    assert report["abstained"] and not report["action_authority"]
    assert not report["native_authority"] and not report["promotion"]
    assert not retrieve(png,"gates",[memory.root])["candidates"]
    assert not retrieve(png,"stages",[memory.root])["candidates"]
    assert memory.status()==before


def test_duplicate_trajectory_across_stores_not_double_counted(tmp_path):
    profile,result,png,memory=source(tmp_path)
    other=VisualMemory(tmp_path/"other")
    other.ingest(profile.root,result.session)
    a=retrieve(png,"platformer",[memory.root])
    b=retrieve(png,"platformer",[memory.root,other.root])
    assert a["candidates"]==b["candidates"]
    with pytest.raises(ValueError,match="Duplicate"):
        retrieve(png,"platformer",[memory.root,memory.root])


def test_retrieval_budget_and_corruption_fail_closed(tmp_path,monkeypatch):
    from cvplay import transfer_retrieval as tr
    _,_,png,memory=source(tmp_path)
    monkeypatch.setattr(tr,"MAX_TRANSITIONS",0)
    with pytest.raises(ValueError,match="capacity"):
        retrieve(png,"platformer",[memory.root])
    monkeypatch.setattr(tr,"MAX_TRANSITIONS",4096)
    with closing(memory._connect(True)) as db,db:
        db.execute("UPDATE episodes SET data='{}'")
    with pytest.raises(ValueError,match="checksum"):
        retrieve(png,"platformer",[memory.root])


def test_skill_matches_are_separate_from_native_evidence(tmp_path):
    from cvplay.core import Action,Skill
    from cvplay.knowledge_library import export_champion
    from PIL import Image
    from io import BytesIO
    profile,_,png,memory=source(tmp_path)
    with Image.open(BytesIO(png)) as im:
        rgb=im.getpixel((0,0))
    version=profile.promote([Skill(0.,0.,rgb,0,Action("s"))],1,0)
    library=tmp_path/"library"
    export_champion(profile.root,library,"stages",version)
    report=retrieve(png,"platformer",[memory.root],library=library)
    assert len(report["skills"])==1
    assert report["skills"][0]["evidence_link"]=="not-established"
    assert not retrieve(png,"gates",[memory.root],library=library)["skills"]
