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
        result=app.jobs.get(job["id"])
        assert result["state"]=="failed"
        assert result["failure"]["stage"]=="recording_admission"
        assert result["failure"]["error_code"]=="recording_admission_space"
        assert not (root/"sessions").exists()
    finally:
        app.close()


def test_refusal_precedes_model_configuration_and_native_input(tmp_path,monkeypatch):
    from cvplay import app_live
    monkeypatch.setattr(app_live,"supported",lambda:True)
    monkeypatch.setattr(app_live,"window_identity",lambda hwnd:(12,34))
    monkeypatch.setattr(app_live,"FOCUS_DELAY",0)
    app=Application(tmp_path,enable_native=True,live_min_free_mib=0)
    def forbidden(*args,**kwargs):
        pytest.fail("No model configuration or native dispatch is allowed")
    monkeypatch.setattr(app.profiles,"authorized_model",forbidden)
    monkeypatch.setattr(app_live,"run_native_hybrid",forbidden)
    try:
        info,root=profile(app)
        monkeypatch.setattr(live_storage_admission.shutil,"disk_usage",lambda path:SimpleNamespace(free=0))
        model={"profile":info["id"],"mode":"model","seconds":10,"window":None,"authorize":True,
               "catalog":[],"authorize_model":True,"max_requests":1,"model_target":{}}
        with pytest.raises(ValueError,match="Insufficient free space"):
            app.live.start(model)
        assert not app.jobs.list() and not (root/"sessions").exists()
        native=app.profiles.create({"label":"Native","game":"windows",
                    "capabilities":{"keys":["a"],"extended":[],"buttons":[]}})
        values=iter([1024*MIB,1024*MIB,0])
        monkeypatch.setattr(live_storage_admission.shutil,"disk_usage",lambda path:SimpleNamespace(free=next(values)))
        body={"profile":native["id"],"mode":"preview","seconds":1,"window":{"hwnd":"5","tid":12,"pid":34},
              "authorize":True,"catalog":[]}
        job=app.live.start(body)
        import time
        deadline=time.monotonic()+3
        while app.jobs.get(job["id"])["state"]=="running" and time.monotonic()<deadline:
            time.sleep(.01)
        result=app.jobs.get(job["id"])
        assert result["state"]=="failed" and result["failure"]["error_code"]=="recording_admission_space"
        assert not (app.profiles._path(native["id"])/"sessions").exists()
    finally:
        app.close()


@pytest.mark.parametrize("quota,reserve",[(True,0),(-1,0),(0,True),(0,16385)])
def test_invalid_policy_limits(tmp_path,quota,reserve):
    with pytest.raises(ValueError,match="admission limits"):
        LiveRecordingAdmission(tmp_path,quota_mib=quota,min_free_mib=reserve)


def test_quota_ignores_unrelated_profile_and_counts_links(tmp_path, monkeypatch):
    import os
    app = Application(tmp_path)
    try:
        _, root = profile(app)
        other = tmp_path / "profiles" / ("f" * 32) / "sessions"
        other.mkdir(parents=True)
        for i in range(10):
            (other / str(i)).touch()
        monkeypatch.setattr(live_storage_admission, "MAX_FILES", 4)
        monkeypatch.setattr(live_storage_admission.shutil, "disk_usage",
                            lambda path: SimpleNamespace(free=1024*MIB))
        name = "a" * 64 + ".png"
        first = root / "sessions" / ("b" * 32) / name
        second = root / "sessions" / ("c" * 32) / name
        first.parent.mkdir(parents=True)
        second.parent.mkdir()
        first.write_bytes(b"abc")
        os.link(first, second)
        policy = LiveRecordingAdmission(tmp_path, quota_mib=65, min_free_mib=0)
        assert policy.check(root, "preview")["profile_recording_logical_bytes"] == 6
        (first.parent / "extra").touch()
        with pytest.raises(ValueError, match="inventory entry limit"):
            policy.check(root, "preview")
    finally:
        app.close()


def test_quota_rejects_nonframe_hardlink(tmp_path, monkeypatch):
    import os
    app = Application(tmp_path)
    try:
        _, root = profile(app)
        directory = root / "sessions"
        directory.mkdir()
        original = directory / "events.jsonl"
        original.touch()
        os.link(original, directory / "alias")
        policy = LiveRecordingAdmission(tmp_path, quota_mib=65, min_free_mib=0)
        with pytest.raises(ValueError, match="Unsupported profile recording member"):
            policy.check(root, "preview")
    finally:
        app.close()


def test_managed_learning_rechecks_actual_remaining_space(tmp_path,monkeypatch):
    import time
    app=Application(tmp_path,live_min_free_mib=0)
    try:
        info,root=profile(app)
        calls=[]
        def disk_usage(path):
            calls.append(path)
            return SimpleNamespace(free=1024*MIB if len(calls)<=3 else 0)
        monkeypatch.setattr(live_storage_admission.shutil,"disk_usage",disk_usage)
        body={"profile":info["id"],"mode":"learn","seconds":15,"window":None,
              "authorize":True,"catalog":[],"episodes":2,"actions":64,"authorize_learning":True}
        job=app.live.start(body)
        deadline=time.monotonic()+10
        while app.jobs.get(job["id"])["state"]=="running" and time.monotonic()<deadline:
            time.sleep(.01)
        row=app.jobs.get(job["id"])
        assert row["state"]=="failed",row
        failure=row["failure"]
        assert failure["stage"]=="recording_admission"
        assert failure["error_code"]=="recording_admission_space"
        assert failure["remaining_recordings"]==1 and failure["actions"]>0
        assert failure["recording_complete"] and len(failure["completed_sessions"])==1
        assert len(calls)==4
        assert {p.name for p in (root/"sessions").iterdir()}==set(failure["completed_sessions"])
    finally:
        app.close()


def test_exact_remaining_recordings_allows_odd_arm_count(tmp_path,monkeypatch):
    app=Application(tmp_path)
    try:
        _,root=profile(app)
        policy=LiveRecordingAdmission(tmp_path,min_free_mib=10)
        monkeypatch.setattr(live_storage_admission.shutil,"disk_usage",
                            lambda path:SimpleNamespace(free=202*MIB))
        assert policy.check_recordings(root,3)["requested_recording_budget_bytes"]==192*MIB
        with pytest.raises(ValueError,match="Insufficient free space"):
            policy.check_recordings(root,4)
        for count in (True,0,17):
            with pytest.raises(ValueError,match="remaining recording count"):
                policy.check_recordings(root,count)
    finally:
        app.close()
