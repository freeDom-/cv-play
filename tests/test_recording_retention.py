from pathlib import Path
import os
import time
from cvplay.frame_dedup import plan as dedup_plan,apply
from cvplay.recording_retention import plan
from cvplay.workspace_storage import usage
from test_frame_dedup import setup
from test_app_service import running,request
import json


def test_storage_unique_bytes_and_retention_are_read_only(tmp_path,monkeypatch):
    root=tmp_path/"workspace"
    files,incomplete,obs=setup(root,monkeypatch)
    before=usage(root)
    assert before["frame_files"]==4 and before["frame_logical_bytes"]==4*len(obs.png)
    apply(root,confirm=dedup_plan(root)["plan"])
    after=usage(root)
    assert after["bytes"]==before["bytes"] and after["unique_file_bytes"]==before["unique_file_bytes"]-len(obs.png)
    assert after["linked_frame_bytes_saved"]==len(obs.png)
    old=time.time()-100*86400
    for frame in files:
        os.utime(frame.parent/"events.jsonl",(old,old))
    result=plan(root,keep=1,days=30)
    assert result["review_count"]==1 and result["protected_sessions"]==4
    assert not result["delete_eligible"] and not result["deleted"]
    assert all(f.exists() for f in files+[incomplete])
    assert not result["dependency_analysis_complete"]


def test_storage_dashboard_read_only_endpoints(tmp_path):
    with running(tmp_path) as server:
        status,body,_=request(server,"GET","/api/v1/storage/usage")
        assert status==200
        report=json.loads(body)
        assert report["allocated_disk_bytes"] is None and not report["automatic_deletion"]
        status,body,_=request(server,"GET","/api/v1/storage/retention")
        assert status==200 and json.loads(body)["delete_eligible"]==[]
