import json
import pytest
from cvplay.app_profiles import ManagedProfiles
from test_app_service import running,request


def test_isolated_profiles_and_model_metadata(tmp_path):
    with running(tmp_path) as server:
        status,body,_=request(server,"GET","/api/v1/games")
        assert status==200 and any(g["id"]=="stages" for g in json.loads(body))
        raw={"label":"First","game":"stages","capabilities":None}
        status,body,_=request(server,"POST","/api/v1/profiles",raw)
        assert status==200
        a=json.loads(body)
        status,body,_=request(server,"POST","/api/v1/profiles",raw|{"label":"Second"})
        b=json.loads(body)
        assert a["id"]!=b["id"]
        assert server.app.profiles.open(a["id"])[1].root!=server.app.profiles.open(b["id"])[1].root
        assert request(server,"POST","/api/v1/profiles/"+a["id"]+"/model",{"model":{
            "endpoint":"http://127.0.0.1:8080/v1","model":"test"}})[0]==200
        assert ManagedProfiles(tmp_path).get(a["id"])["model"]["model"]=="test"
        assert ManagedProfiles(tmp_path).get(b["id"])["model"] is None
        assert request(server,"POST","/api/v1/profiles/"+a["id"]+"/model",{"model":{
            "endpoint":"http://user:password@localhost","model":"test"}})[0]==400
        assert request(server,"GET","/assets/app.js",auth=False)[0]==200
        assert request(server,"GET","/assets/../app_service.py",auth=False)[0]==404
        assert request(server,"GET","/api/v1/profiles/"+a["id"],auth=False)[0]==401


def test_native_scope_and_offline_scope(tmp_path):
    store=ManagedProfiles(tmp_path)
    with pytest.raises(ValueError):
        store.create({"label":"bad","game":"stages","capabilities":{"keys":["a"],"extended":[],"buttons":[]}})
    with pytest.raises(ValueError):
        store.create({"label":"bad","game":"windows","capabilities":{"keys":["f12"],"extended":[],"buttons":[]}})
    row=store.create({"label":"native","game":"windows","capabilities":{"keys":["a"],"extended":[],"buttons":[]}})
    assert row["capabilities"]["keys"]==["a"]
    assert store.list()[0]["game"]=="windows"
    with pytest.raises(KeyError):
        store.get("../outside")


def test_profile_scope_cannot_be_rebound(tmp_path):
    store=ManagedProfiles(tmp_path)
    row=store.create({"label":"One","game":"stages","capabilities":None})
    info,profile=store.open(row["id"])
    from contextlib import closing
    with closing(profile.connect()) as db,db:
        db.execute("UPDATE metadata SET value='gates' WHERE key='environment'")
    with pytest.raises(ValueError,match="environment"):
        store.get(row["id"])
