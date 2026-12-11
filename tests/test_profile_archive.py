from contextlib import closing
import sqlite3
import threading
import pytest

from cvplay.app_profiles import ManagedProfiles
from cvplay.training import TrainingJobs, TrainingSpec
from cvplay.demo import DemoGame
from test_app_service import running, request
from test_app_training import call


def test_archive_and_restore_preserve_profile_data(tmp_path):
    with running(tmp_path) as server:
        profile=call(server,"POST","profiles",{"label":"Demo","game":"stages","capabilities":None})
        ident=profile["id"]
        _,stored=server.app.profiles.open(ident)
        stored.set_setting("test_archive","keep me")
        path="profiles/"+ident
        assert request(server,"POST","/api/v1/"+path+"/archive",{"label":"Wrong"})[0]==400
        assert request(server,"POST","/api/v1/"+path+"/archive",{"label":"Demo"},auth=False)[0]==401
        result=call(server,"POST",path+"/archive",{"label":"Demo"})
        assert result["id"]==ident
        assert call(server,"GET","profiles")==[]
        archived=call(server,"GET","profiles/archived")
        assert len(archived)==1 and archived[0]["id"]==ident
        assert request(server,"GET","/api/v1/"+path)[0]==404
        assert stored.root.is_dir() and stored.setting("test_archive")=="keep me"
        assert ManagedProfiles(tmp_path).list()==[]
        assert call(server,"POST",path+"/restore",{})["id"]==ident
        assert call(server,"GET","profiles/archived")==[]
        assert server.app.profiles.open(ident)[1].setting("test_archive")=="keep me"


def test_archive_rejects_active_application_job(tmp_path):
    with running(tmp_path) as server:
        profile=call(server,"POST","profiles",{"label":"Demo","game":"stages","capabilities":None})
        entered=threading.Event()
        def task(stop,progress):
            entered.set()
            stop.wait(5)
            return {}
        job=server.app.jobs.start("test",task)
        assert entered.wait(1)
        try:
            assert request(server,"POST","/api/v1/profiles/"+profile["id"]+"/archive",{"label":"Demo"})[0]==409
        finally:
            server.app.jobs.cancel(job["id"])


def test_archive_rejects_durable_claim(tmp_path):
    store=ManagedProfiles(tmp_path)
    row=store.create({"label":"Demo","game":"stages","capabilities":None})
    _,profile=store.open(row["id"])
    jobs=TrainingJobs(profile)
    # Represent a claim surviving a stopped worker without launching training.
    with closing(jobs.connect()) as db,db:
        db.execute("INSERT INTO jobs VALUES (?,?,?,?,?,'running',?,NULL,NULL)",
                   ("test",0,"{}","{}","[]","claim"))
    with pytest.raises(ValueError,match="claimed job"):
        store.archive(row["id"],{"label":"Demo"})
    assert store.list()[0]["id"]==row["id"]


def test_archive_rejects_profile_symlink(tmp_path):
    store=ManagedProfiles(tmp_path)
    row=store.create({"label":"Demo","game":"stages","capabilities":None})
    path=store._path(row["id"])
    outside=tmp_path/"outside.sqlite3"
    outside.write_bytes(b"untouched")
    try:
        (path/"experiments.sqlite3").symlink_to(outside)
    except OSError:
        pytest.skip("Symlink creation unavailable")
    with pytest.raises(ValueError,match="symlink"):
        store.archive(row["id"],{"label":"Demo"})
    assert outside.read_bytes()==b"untouched"
