from pathlib import Path
import pytest
from cvplay.app_service import Application
from cvplay.workspace_storage import backup,verify,restore,retention,usage,lease
from test_app_service import running,request


def test_backup_restore_and_retention(tmp_path):
    root=tmp_path/"workspace"
    app=Application(root)
    info=app.profiles.create({"label":"Test","game":"stages","capabilities":None})
    app.close()
    store=tmp_path/"backups"
    first=backup(root,store)
    second=backup(root,store)
    assert verify(store/first["id"])["id"]==first["id"]
    assert usage(root)["bytes"]>0
    dest=tmp_path/"restored"
    assert restore(store/first["id"],dest)["restored"]
    restored=Application(dest)
    try:
        assert restored.profiles.get(info["id"])==info
    finally:
        restored.close()
    assert retention(store,keep=1)["eligible"]==[first["id"]]
    with pytest.raises(ValueError):
        restore(store/second["id"],dest)
    path=store/first["id"]/"profiles.sqlite3"
    with path.open("ab") as handle:handle.write(b"tamper")
    with pytest.raises(ValueError):
        verify(store/first["id"])
    with pytest.raises(ValueError):
        restore(store/first["id"],tmp_path/"bad")
    assert not (tmp_path/"bad").exists()


def test_lease_and_storage_scope(tmp_path):
    root=tmp_path/"workspace"
    app=Application(root);app.close()
    with lease(root):
        with pytest.raises(ValueError,match="in use"):
            backup(root,tmp_path/"backups")
    with pytest.raises(ValueError):
        backup(root,root/"nested")
    with running(tmp_path/"server") as server:
        assert request(server,"GET","/api/v1/storage/usage")[0]==200


def test_committed_wal_is_in_snapshot(tmp_path):
    import sqlite3
    from contextlib import closing
    root=tmp_path/"workspace"
    app=Application(root);app.close()
    with closing(sqlite3.connect(root/"profiles.sqlite3")) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE backup_probe (value INTEGER)")
        db.execute("INSERT INTO backup_probe VALUES (42)")
        db.commit()
        assert (root/"profiles.sqlite3-wal").exists()
        result=backup(root,tmp_path/"backups")
        path=tmp_path/"backups"/result["id"]
        assert not (path/"profiles.sqlite3-wal").exists()
        with closing(sqlite3.connect(path/"profiles.sqlite3")) as restored:
            assert restored.execute("SELECT value FROM backup_probe").fetchall()==[(42,)]
