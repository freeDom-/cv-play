from contextlib import closing
import json
import pytest
from PIL import Image

from cvplay.core import Action,Observation,Skill
from cvplay.knowledge_library import KnowledgeLibrary,export_champion
from cvplay.storage import Profile


def source(root):
    profile=Profile(root)
    profile.bind_environment("stages")
    skill=Skill(.5,.5,(220,40,40),0,Action("s"))
    ident=profile.promote([skill],1,0)
    return profile,ident


def test_explicit_export_is_immutable_candidate_only(tmp_path):
    profile,ident=source(tmp_path/"source")
    root=tmp_path/"library"
    before=profile.versions()
    report=export_champion(profile.root,root,"stages",ident)
    assert report==export_champion(profile.root,root,"stages",ident)
    lib=KnowledgeLibrary(root)
    rows=lib.entries()
    assert len(rows)==1 and rows[0]["id"]==report["entries"][0]
    assert rows[0]["authority"]=="candidate-only" and not report["promotion"]
    assert rows[0]["source_version"]==ident
    assert rows[0]["source_snapshot"]==report["source_snapshot"]
    assert profile.versions()==before
    obs=Observation.from_image(Image.new("RGB",(32,32),(220,40,40)))
    assert not lib.search(obs,"stages")
    assert not lib.search(obs,"gates") # incompatible key
    with pytest.raises(ValueError):
        export_champion(profile.root,root,"gates",ident)
    with pytest.raises(ValueError):
        export_champion(profile.root,root,"stages",ident+1)
    with pytest.raises(ValueError):
        export_champion(profile.root,profile.root,"stages",ident)


def test_capacity_transaction_and_corruption(tmp_path,monkeypatch):
    from cvplay import knowledge_library as knowledge
    profile,ident=source(tmp_path/"source")
    root=tmp_path/"library"
    report=export_champion(profile.root,root,"stages",ident)
    lib=KnowledgeLibrary(root)
    version=profile.promote([Skill(.5,.5,(40,180,60),0,Action("d"))],2,1)
    monkeypatch.setattr(knowledge,"MAX_ENTRIES",1)
    with pytest.raises(ValueError,match="capacity"):
        export_champion(profile.root,root,"stages",version)
    assert len(lib.entries())==1
    with closing(lib.connect(True)) as db,db:
        db.execute("UPDATE entries SET data=data||' ' WHERE id=?",(report["entries"][0],))
    with pytest.raises(ValueError,match="checksum"):
        lib.entries()


def test_cli_export_and_read_only_list(tmp_path,capsys):
    from cvplay.cli import main
    profile,ident=source(tmp_path/"source")
    root=tmp_path/"library"
    main(["--profile",str(profile.root),"knowledge-export","--library",str(root),"--game","stages","--version",str(ident)])
    report=json.loads(capsys.readouterr().out)
    main(["knowledge-list","--library",str(root)])
    rows=json.loads(capsys.readouterr().out)
    assert [r["id"] for r in rows]==report["entries"]


def test_positive_search_and_profile_boundary(tmp_path):
    profile=Profile(tmp_path/"anchors")
    profile.bind_environment("anchors")
    from cvplay.actions import ExtendedAction
    from cvplay.relative import RelativeSkill,Anchor
    skill=RelativeSkill(Anchor((6,1,1)),ExtendedAction.parse(dict(kind="click",button="left",point=[0,0])))
    ident=profile.promote([skill],1,0)
    libroot=tmp_path/"library"
    export_champion(profile.root,libroot,"anchors",ident)
    from PIL import ImageDraw
    im=Image.new("RGB",(320,240),"black")
    ImageDraw.Draw(im).rectangle((80,80,139,139),fill=(208,48,48))
    obs=Observation.from_image(im)
    found=KnowledgeLibrary(libroot).search(obs,"moving")
    assert len(found)==1 and found[0]["game"]=="anchors"
    with pytest.raises(ValueError):
        export_champion(profile.root,profile.root/"nested","anchors",ident)
    with pytest.raises(ValueError):
        KnowledgeLibrary(profile.root).add([{k:v for k,v in found[0].items() if k!="id"}])
    with pytest.raises((ValueError,OSError)):
        KnowledgeLibrary(libroot).search(Observation(b"not an image",0),"moving")
