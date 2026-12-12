from pathlib import Path
from PIL import Image
import os
import pytest
from cvplay.app_service import Application
from cvplay.storage import Recording
from cvplay.core import Observation
from cvplay.frame_dedup import plan,apply
from cvplay.workspace_storage import backup,restore,verify,usage,lease
from cvplay.replay import _frame


def setup(root):
    app=Application(root)
    try:
        info=app.profiles.create({"label":"Moving","game":"moving","capabilities":None})
        other=app.profiles.create({"label":"Other","game":"moving","capabilities":None})
        paths=[app.profiles._path(i["id"]) for i in (info,other)]
    finally:
        app.close()
    obs=Observation.from_image(Image.new("RGB",(32,32),"red"))
    files=[]
    for profile in (paths[0],paths[0],paths[1]):
        rec=Recording(profile)
        name=rec.frame(obs)
        rec.event("initial_observation",frame=name,terminal=False)
        rec.event("session_end",steps=0,terminal=False)
        files.append(rec.path/name)
    rec=Recording(paths[0])
    name=rec.frame(obs)
    rec.event("initial_observation",frame=name,terminal=False)
    return files,rec.path/name,obs


def test_dedup_preserves_replay_paths_and_backup_restore(tmp_path):
    root=tmp_path/"workspace"
    files,incomplete,obs=setup(root)
    p=plan(root)
    assert p["replacements"]==1 and p["estimated_unique_file_bytes_saved"]==len(obs.png)
    assert p["skipped_sessions"]==1
    with pytest.raises(ValueError,match="plan changed"):
        apply(root,confirm="0"*64)
    assert not os.path.samefile(files[0],files[1])
    result=apply(root,confirm=p["plan"])
    assert result["completed_replacements"]==1 and not result["remaining_replacements"]
    assert os.path.samefile(files[0],files[1])
    assert not os.path.samefile(files[0],files[2]) and not os.path.samefile(files[0],incomplete)
    for path in files+[incomplete]:
        assert _frame(path.parent,path.name,obs.digest)==obs.png
    assert usage(root)["bytes"]>0
    saved=backup(root,tmp_path/"backups")
    snapshot=tmp_path/"backups"/saved["id"]
    verify(snapshot)
    dest=tmp_path/"restored"
    restore(snapshot,dest)
    restored=[dest/path.relative_to(root) for path in files]
    assert all(path.read_bytes()==obs.png for path in restored)
    assert not os.path.samefile(restored[0],restored[1])


def test_external_hardlink_rejected_and_workspace_lease_required(tmp_path):
    root=tmp_path/"workspace"
    files,_,_=setup(root)
    with lease(root):
        with pytest.raises(ValueError,match="in use"):
            plan(root)
    external=tmp_path/"external.png"
    os.link(files[0],external)
    with pytest.raises(ValueError,match="hardlink"):
        plan(root)
    external.unlink()
    assert plan(root)["replacements"]==1


def test_interrupted_alias_recovery_keeps_original_frames(tmp_path):
    from cvplay.frame_dedup import recover
    root=tmp_path/"workspace"
    files,_,obs=setup(root)
    temp=files[1].parent/(".dedup-"+obs.digest+"-"+"a"*32+".tmp")
    os.link(files[0],temp)
    with pytest.raises(ValueError,match="temporary alias"):
        plan(root)
    result=recover(root)
    assert result["recovered_temporary_aliases"]==1 and not temp.exists()
    assert all(f.read_bytes()==obs.png for f in files)
    assert plan(root)["replacements"]==1
    temp.write_bytes(obs.png)
    with pytest.raises(ValueError,match="temporary alias"):
        recover(root)
    assert temp.exists()
