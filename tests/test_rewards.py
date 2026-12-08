from PIL import Image
import pytest

from cvplay.core import Observation
from cvplay.rewards import RewardRule, RewardStore
from cvplay.storage import Profile, Recording


def recordings(profile, marker, *, reversed_labels=False, excluded=False):
    rec = Recording(profile.root)
    for i in range(4+int(excluded)):
        positive = i%2 == 0
        old = Image.new("RGB",(32,32),(20,20,20))
        old.putpixel((0,0),(marker,i,0))
        new = old.copy()
        if positive:
            new.putpixel((16,16),(220,40,40))
        else:
            new.putpixel((1,1),(255,255,255))
        a,b = Observation.from_image(old),Observation.from_image(new)
        rec.frame(a)
        rec.frame(b)
        reward = 1 if positive != reversed_labels else -1
        profile.record(rec.id,i,a.digest,b.digest,"a","test",reward,None,
                       reward_source="visual_proxy" if i == 4 else "native")
    return rec.id


def test_discovery_validates_disjoint_native_recordings(tmp_path):
    profile=Profile(tmp_path)
    dev,test=recordings(profile,1,excluded=True),recordings(profile,2)
    store=RewardStore(profile)
    result=store.discover([dev],[test])
    assert result["passed"] and result["reward_source"]=="visual_proxy"
    assert result["development_counts"]["excluded"]==1
    assert result["holdout_metrics"]==dict(tp=2,tn=2,fp=0,fn=0,balanced_accuracy=1)
    assert RewardStore(Profile(tmp_path)).get(result["id"])==result
    assert len(store.list())==1
    assert profile.champion()==(None,[])
    with profile.connect() as db:
        a,b=db.execute("SELECT before_hash,after_hash FROM evidence WHERE session=? ORDER BY step LIMIT 1",(test,)).fetchone()
    pred=store.predict(result["id"],tmp_path/"sessions"/test/(a+".png"),tmp_path/"sessions"/test/(b+".png"))
    assert pred==dict(report=result["id"],reward=1.0,terminal=None,reward_source="visual_proxy")


def test_failed_holdout_is_not_refitted_or_activated(tmp_path):
    profile=Profile(tmp_path)
    dev=recordings(profile,1)
    passed=recordings(profile,2)
    failed=recordings(profile,3,reversed_labels=True)
    store=RewardStore(profile)
    first=store.discover([dev],[passed])
    second=store.discover([dev],[failed])
    assert first["rule"]==second["rule"] and not second["passed"]
    assert second["holdout_metrics"]["balanced_accuracy"]==0
    with pytest.raises(ValueError,match="did not pass"):
        store.predict(second["id"],None,None)


def test_leakage_and_session_validation(tmp_path):
    profile=Profile(tmp_path)
    a,b=recordings(profile,1),recordings(profile,1)
    store=RewardStore(profile)
    with pytest.raises(ValueError,match="disjoint"):
        store.discover([a],[a])
    with pytest.raises(ValueError,match="identical decoded"):
        store.discover([a],[b])
    with pytest.raises(ValueError,match="session IDs"):
        store.discover(["../secret"],[b])
    assert store.list()==[]


def test_corrupt_recording_is_rejected(tmp_path):
    profile=Profile(tmp_path)
    a,b=recordings(profile,1),recordings(profile,2)
    next((tmp_path/"sessions"/a).glob("*.png")).write_bytes(b"tampered")
    with pytest.raises(ValueError,match="hash mismatch"):
        RewardStore(profile).discover([a],[b])


def test_rule_strict_schema():
    for raw in ({"schema_version":True,"probe":0,"color":None},
                {"schema_version":1,"probe":True,"color":None},
                {"schema_version":1,"probe":0,"color":[1,2,256]}):
        with pytest.raises(ValueError):
            RewardRule.parse(raw)


def test_reencoded_transitions_cannot_cross_holdout(tmp_path):
    import hashlib
    from io import BytesIO
    from contextlib import closing
    profile=Profile(tmp_path)
    a,b=recordings(profile,1),recordings(profile,1)
    with closing(profile.connect()) as db, db:
        rows=db.execute("SELECT step,before_hash,after_hash FROM evidence WHERE session=?",(b,)).fetchall()
        for step,old_before,old_after in rows:
            new_hashes=[]
            for digest in (old_before,old_after):
                with Image.open(tmp_path/"sessions"/b/(digest+".png")) as im:
                    buffer=BytesIO()
                    im.save(buffer,format="PNG",compress_level=0)
                data=buffer.getvalue()
                new=hashlib.sha256(data).hexdigest()
                assert new!=digest
                (tmp_path/"sessions"/b/(new+".png")).write_bytes(data)
                new_hashes.append(new)
            db.execute("UPDATE evidence SET before_hash=?,after_hash=? WHERE session=? AND step=?",
                       (*new_hashes,b,step))
    with pytest.raises(ValueError,match="identical decoded"):
        RewardStore(profile).discover([a],[b])


def test_dataset_read_budget(tmp_path, monkeypatch):
    from cvplay import rewards
    profile=Profile(tmp_path)
    a,b=recordings(profile,1),recordings(profile,2)
    monkeypatch.setattr(rewards,"MAX_DATASET_BYTES",20)
    with pytest.raises(ValueError,match="byte limit"):
        RewardStore(profile).discover([a],[b])


def test_reward_cli_report_roundtrip(tmp_path,capsys):
    import json
    from cvplay.cli import main
    profile=Profile(tmp_path)
    a,b=recordings(profile,1),recordings(profile,2)
    main(["--profile",str(tmp_path),"reward-discover","--development",a,"--holdout",b])
    report=json.loads(capsys.readouterr().out)
    main(["--profile",str(tmp_path),"reward-show",report["id"]])
    assert json.loads(capsys.readouterr().out)==report
