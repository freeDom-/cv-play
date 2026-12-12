from types import SimpleNamespace
import pytest
from cvplay.app_service import Application
from cvplay.live_storage_admission import LiveRecordingAdmission,MIB
from cvplay import live_storage_admission


def profile(app):
    info=app.profiles.create({"label":"Moving","game":"moving","capabilities":None})
    return info,app.profiles._path(info["id"])


def test_batch_admission_counts_paired_arms_and_reserve(tmp_path,monkeypatch):
    app=Application(tmp_path)
    try:
        _,root=profile(app)
        policy=LiveRecordingAdmission(tmp_path,min_free_mib=10)
        monkeypatch.setattr(live_storage_admission.shutil,"disk_usage",lambda path:SimpleNamespace(free=137*MIB))
        assert policy.check(root,"learn",1)["requested_recordings"]==1
        with pytest.raises(ValueError,match="Insufficient free space"):
            policy.check(root,"evaluate",1)
        monkeypatch.setattr(live_storage_admission.shutil,"disk_usage",lambda path:SimpleNamespace(free=138*MIB))
        assert policy.check(root,"evaluate",1)["requested_recording_budget_bytes"]==128*MIB
    finally:
        app.close()


def test_quota_rejects_before_job_or_recording(tmp_path,monkeypatch):
    app=Application(tmp_path,live_recording_quota_mib=64,live_min_free_mib=0)
    try:
        info,root=profile(app)
        monkeypatch.setattr(live_storage_admission.shutil,"disk_usage",lambda path:SimpleNamespace(free=1024*MIB))
        path=root/"sessions"/"old"
        path.mkdir(parents=True)
        (path/"old.txt").write_text("x")
        body={"profile":info["id"],"mode":"preview","seconds":1,"window":None,"authorize":True,"catalog":[]}
        with pytest.raises(ValueError,match="recording quota"):
            app.live.start(body)
        assert not app.jobs.list() and list((root/"sessions").iterdir())==[path]
        assert app.api("GET",["status"],None)["live_storage_admission"]["profile_recording_quota_bytes"]==64*MIB
    finally:
        app.close()


def test_admission_rechecked_before_native_or_offline_execution(tmp_path,monkeypatch):
    app=Application(tmp_path,live_min_free_mib=0)
    try:
        info,root=profile(app)
        values=iter([1024*MIB,0])
        monkeypatch.setattr(live_storage_admission.shutil,"disk_usage",lambda path:SimpleNamespace(free=next(values)))
        body={"profile":info["id"],"mode":"preview","seconds":1,"window":None,"authorize":True,"catalog":[]}
        job=app.live.start(body)
        import time
        deadline=time.monotonic()+3
        while app.jobs.get(job["id"])["state"]=="running" and time.monotonic()<deadline:
            time.sleep(.01)
        assert app.jobs.get(job["id"])["state"]=="failed"
        assert not (root/"sessions").exists()
    finally:
        app.close()
