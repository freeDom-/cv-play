from contextlib import closing
from PIL import Image
from cvplay.core import Observation,Skill,Action
from cvplay.storage import Recording
from test_app_service import running,request
from test_app_training import call


def test_read_only_knowledge_and_frame_integrity(tmp_path):
    with running(tmp_path) as server:
        p=call(server,"POST","profiles",{"label":"Demo","game":"stages","capabilities":None})
        q=call(server,"POST","profiles",{"label":"Other","game":"stages","capabilities":None})
        _,profile=server.app.profiles.open(p["id"])
        skill=Skill(.5,.5,(255,0,0),0,Action("a"))
        # A local test recording exercises display integrity, not a simulator proof.
        rec=Recording(profile.root)
        obs=Observation.from_image(Image.new("RGB",(32,32),"red"))
        after=Observation.from_image(Image.new("RGB",(32,32),"blue"))
        before_name=rec.frame(obs);after_name=rec.frame(after)
        rec.event("configuration",mode="train")
        rec.event("initial_observation",frame=before_name,terminal=False)
        rec.event("action_request",step=0,key="a",before=before_name,source="skill")
        rec.event("action_result",step=0,after=after_name,reward=1,reward_source="native",terminal=True)
        rec.event("session_end",steps=1,terminal=True,reward=1)
        profile.record(rec.id,0,obs.digest,after.digest,"a","test",1,skill)
        version=profile.promote([skill],1,0)
        base="profiles/"+p["id"]
        knowledge=call(server,"GET",base+"/knowledge")
        assert knowledge["champion"]==version and knowledge["candidates"][0]["positive_native_count"]==1
        assert call(server,"GET",base+"/versions/"+str(version))["skills"]==[skill.to_dict()]
        assert call(server,"POST",base+"/catalog/validate",{"skills":[skill.to_dict()]})["authority"]=="operator-candidate"
        invalid=skill.to_dict()|{"key":"z"}
        assert request(server,"POST","/api/v1/"+base+"/catalog/validate",{"skills":[invalid]})[0]==400
        assert call(server,"GET",base+"/sessions")["sessions"][0]["id"]==rec.id
        timeline=call(server,"GET",base+"/sessions/"+rec.id+"/page/0")
        assert timeline["complete_recording"] and not timeline["native_evidence_verified"]
        path=base+"/sessions/"+rec.id+"/frames/"+obs.digest
        frame=call(server,"GET",path)
        assert frame["checksum_verified"] and frame["dimensions"]==[32,32]
        assert request(server,"GET","/api/v1/profiles/"+q["id"]+"/sessions/"+rec.id+"/page/0")[0]==404
        unreferenced=Observation.from_image(Image.new("RGB",(32,32),"green"))
        rec.frame(unreferenced)
        assert request(server,"GET","/api/v1/"+base+"/sessions/"+rec.id+"/frames/"+unreferenced.digest)[0]==404
        (rec.path/before_name).write_bytes(after.png)
        assert request(server,"GET","/api/v1/"+path)[0]==400
        with closing(profile.connect()) as db:
            assert db.execute("SELECT COUNT(*) FROM versions").fetchone()[0]==1
            assert db.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]==1


def test_incomplete_recording_not_marked_complete(tmp_path):
    with running(tmp_path) as server:
        p=call(server,"POST","profiles",{"label":"Demo","game":"stages","capabilities":None})
        _,profile=server.app.profiles.open(p["id"])
        rec=Recording(profile.root)
        obs=Observation.from_image(Image.new("RGB",(32,32),"red"))
        rec.event("action_request",step=0,key="a",before=rec.frame(obs),source="skill")
        rec.event("session_error",error_type="InterruptedError")
        row=call(server,"GET","profiles/"+p["id"]+"/sessions/"+rec.id+"/page/0")
        assert not row["complete_recording"]


def test_catalog_validation_does_not_promote_proxy_evidence(tmp_path):
    with running(tmp_path) as server:
        p=call(server,"POST","profiles",{"label":"Demo","game":"stages","capabilities":None})
        _,profile=server.app.profiles.open(p["id"])
        skill=Skill(.5,.5,(255,0,0),0,Action("a"))
        profile.record("a"*32,0,"a"*64,"b"*64,"a","proxy",1,skill,reward_source="visual_proxy")
        report=call(server,"GET","profiles/"+p["id"]+"/knowledge")
        assert report["candidates"]==[] and report["champion"] is None
        assert report["evidence"][0]["reward_source"]=="visual_proxy"
        result=call(server,"POST","profiles/"+p["id"]+"/catalog/validate",{"skills":[skill.to_dict()]})
        assert not result["promotion"] and not result["native_evidence"]
        assert call(server,"GET","profiles/"+p["id"]+"/knowledge")["candidates"]==[]


def test_offline_preview_records_without_learning(tmp_path):
    from test_app_training import wait
    with running(tmp_path) as server:
        p=call(server,"POST","profiles",{"label":"Demo","game":"stages","capabilities":None})
        job=call(server,"POST","live/start",{"profile":p["id"],"mode":"preview","seconds":1,
            "window":None,"authorize":True,"catalog":[]})
        result=wait(server,job["id"])
        assert result["state"]=="complete",result
        session=result["result"]["session"]
        base="profiles/"+p["id"]+"/sessions/"+session
        report=call(server,"GET",base+"/page/0")
        assert report["complete_recording"]
        assert not any(e["event"]=="action_request" for e in report["events"])
        digest=next(e["frames"][0] for e in report["events"] if e["event"]=="initial_observation")
        assert call(server,"GET",base+"/frames/"+digest)["checksum_verified"]
        assert call(server,"GET","profiles/"+p["id"]+"/knowledge")["evidence"]==[]
