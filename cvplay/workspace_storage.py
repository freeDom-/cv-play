"""Offline workspace backups, bounded inventory and explicit backup retention.

Workspace owners must stop external CLI writers before maintenance. The
application and maintenance commands share an advisory exclusive lease.
No training evidence or live workspace files are deleted by retention.
"""
from contextlib import contextmanager,closing
from hashlib import sha256
from pathlib import Path,PurePosixPath
import json
import os
import re
import shutil
import sqlite3
import stat
import tempfile
import time
import uuid
from collections import defaultdict

from .storage import canonical

LOCK=".workspace.lock"
MANIFEST="backup-manifest.json"
MAX_FILES=20000
MAX_BYTES=16*1024**3
MAX_MANIFEST=8*1024**2
BLOCK=1024**2
ID=re.compile(r"[a-f0-9]{32}")
DIGEST=re.compile(r"[a-f0-9]{64}")


@contextmanager
def lease(root):
    root=Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected existing workspace directory")
    path=root/LOCK
    if path.is_symlink() or path.exists() and not path.is_file():
        raise ValueError("Invalid workspace lease")
    with path.open("a+b") as handle:
        if os.name=="nt":
            import msvcrt
            handle.seek(0,2)
            if handle.tell()==0:
                handle.write(b"0");handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as exc:
                raise ValueError("Workspace is in use") from exc
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError as exc:
                raise ValueError("Workspace is in use") from exc
        try:
            yield
        finally:
            if os.name=="nt":
                handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(handle.fileno(),fcntl.LOCK_UN)


def _safe_name(name):
    if (type(name) is not str or len(name)>1024 or "\\" in name or ":" in name or
            any(ord(c)<32 for c in name) or not name):
        raise ValueError("Invalid backup member")
    path=PurePosixPath(name)
    if path.is_absolute() or path.as_posix()!=name or any(
            x in ("",".","..") or x.endswith((".", " ")) or
            x.split(".")[0].upper() in {"CON","PRN","AUX","NUL",*(f"COM{i}" for i in range(1,10)),*(f"LPT{i}" for i in range(1,10))}
            for x in path.parts):
        raise ValueError("Unsafe backup member")
    return path


def _scan_error(error):
    raise error


def _managed_frame(name):
    parts=PurePosixPath(name).parts
    if (len(parts)==5 and parts[0]=="profiles" and ID.fullmatch(parts[1])
            and parts[2]=="sessions" and ID.fullmatch(parts[3])
            and parts[4].endswith(".png") and DIGEST.fullmatch(parts[4][:-4])):
        return parts[1],parts[4][:-4]
    return None


def _dedup_temp(name):
    parts=PurePosixPath(name).parts
    if len(parts)!=5:
        return None
    match=re.fullmatch(r"\.dedup-([a-f0-9]{64})-[a-f0-9]{32}\.tmp",parts[4])
    if match is None:
        return None
    target=PurePosixPath(*parts[:4],match[1]+".png").as_posix()
    return target if _managed_frame(target) is not None else None


def _scan(root,*,skip=frozenset(),allow_frame_links=False,allow_dedup_temps=False):
    root=Path(root)
    if root.is_symlink() or not root.is_dir() or getattr(root.lstat(),"st_file_attributes",0)&0x400:
        raise ValueError("Invalid storage directory")
    files=[]
    total=0
    visited=0
    folded=set()
    linked=defaultdict(list)
    for current,dirs,names in os.walk(root,followlinks=False,onerror=_scan_error):
        for name in sorted(dirs+names):
            visited+=1
            if visited>MAX_FILES:
                raise ValueError("Storage inventory entry limit exceeded")
            path=Path(current)/name
            relative=path.relative_to(root).as_posix()
            _safe_name(relative)
            info=path.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info,"st_file_attributes",0)&0x400:
                raise ValueError("Symlinks and reparse points are not supported")
            key=relative.casefold()
            if key in folded:
                raise ValueError("Case-insensitive path collision")
            folded.add(key)
            if stat.S_ISDIR(info.st_mode):
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("Unsupported storage member")
            temp_target=_dedup_temp(relative)
            if temp_target is not None and (not allow_dedup_temps or info.st_nlink<2):
                raise ValueError("Interrupted frame deduplication temporary alias; use frame-dedup-recover offline")
            if info.st_nlink!=1:
                scope=_managed_frame(temp_target if temp_target is not None else relative)
                if not allow_frame_links or scope is None or info.st_ino<=0 or relative in skip:
                    raise ValueError("Unsupported storage member")
                linked[info.st_dev,info.st_ino].append((relative,scope,info.st_nlink,info.st_size))
            if relative in skip:
                continue
            total+=info.st_size
            if total>MAX_BYTES:
                raise ValueError("Storage byte limit exceeded")
            files.append((relative,info.st_size))
    for group in linked.values():
        name,scope,links,size=group[0]
        if (len(group)!=links or any(row[1:]!=(scope,links,size) for row in group)
                or not any(_managed_frame(row[0])==scope for row in group)
                or _hash(root/name)!=(size,scope[1])):
            raise ValueError("Unverified or external frame hardlink")
    return sorted(files)


def usage(root):
    root=Path(root)
    rows=_scan(root,skip={LOCK},allow_frame_links=True)
    groups={}
    profile_rows={}
    linked=set()
    unique=frame_bytes=frame_unique=frames=0
    for name,size in rows:
        key=name.split("/")[0]
        groups[key]=groups.get(key,0)+size
        info=(root/name).lstat()
        if info.st_size!=size or not stat.S_ISREG(info.st_mode):
            raise ValueError("Storage inventory changed during scan")
        first=info.st_nlink==1 or (info.st_dev,info.st_ino) not in linked
        if info.st_nlink>1:
            linked.add((info.st_dev,info.st_ino))
        if first:
            unique+=size
        frame=_managed_frame(name)
        if frame is not None:
            frames+=1
            frame_bytes+=size
            if first:
                frame_unique+=size
        parts=PurePosixPath(name).parts
        if len(parts)>=3 and parts[0]=="profiles" and ID.fullmatch(parts[1]):
            row=profile_rows.setdefault(parts[1],dict(files=0,logical_bytes=0,unique_file_bytes=0,frame_files=0,frame_logical_bytes=0,frame_unique_bytes=0))
            row["files"]+=1
            row["logical_bytes"]+=size
            row["unique_file_bytes"]+=size if first else 0
            if frame is not None:
                row["frame_files"]+=1
                row["frame_logical_bytes"]+=size
                row["frame_unique_bytes"]+=size if first else 0
    logical=sum(size for _,size in rows)
    profile_count=len(profile_rows)
    return dict(files=len(rows),bytes=logical,groups=groups,
                logical_bytes=logical,unique_file_bytes=unique,
                linked_frame_bytes_saved=frame_bytes-frame_unique,
                frame_files=frames,frame_logical_bytes=frame_bytes,frame_unique_bytes=frame_unique,
                profiles=[dict(profile=ident,**row) for ident,row in sorted(profile_rows.items())[:100]],
                profile_directory_count=profile_count,profiles_truncated=profile_count>100,
                max_files=MAX_FILES,max_bytes=MAX_BYTES,allocated_disk_bytes=None,
                automatic_deletion=False)


def _hash(path):
    digest=sha256()
    size=0
    with path.open("rb") as handle:
        while chunk:=handle.read(BLOCK):
            size+=len(chunk)
            if size>MAX_BYTES:
                raise ValueError("Storage byte limit exceeded")
            digest.update(chunk)
    return size,digest.hexdigest()


def _sqlite(source,dest):
    with closing(sqlite3.connect(source.resolve().as_uri()+"?mode=ro",uri=True,timeout=5)) as src:
        src.execute("PRAGMA query_only=ON")
        with closing(sqlite3.connect(dest)) as out:
            src.backup(out)
            if out.execute("PRAGMA quick_check").fetchall()!=[("ok",)]:
                raise ValueError("SQLite backup integrity check failed")


def _separate(a,b):
    a,b=Path(a).resolve(),Path(b).resolve()
    if a==b or a in b.parents or b in a.parents:
        raise ValueError("Backup and workspace must be separate")


def _copy_verified(src,dst,expected_size,expected_digest=None):
    dst.parent.mkdir(parents=True,exist_ok=True)
    digest=sha256()
    size=0
    with src.open("rb") as inp,dst.open("xb") as out:
        while chunk:=inp.read(BLOCK):
            size+=len(chunk)
            if size>expected_size:
                raise ValueError("Storage member grew during copy")
            digest.update(chunk);out.write(chunk)
        out.flush();os.fsync(out.fileno())
    value=digest.hexdigest()
    if size!=expected_size or expected_digest is not None and value!=expected_digest:
        raise ValueError("Storage member changed or hash differs")
    return dict(bytes=size,sha256=value)


def backup(root,store):
    root,store=Path(root),Path(store)
    _separate(root,store)
    if store.is_symlink():
        raise ValueError("Invalid backup store")
    store.mkdir(parents=True,exist_ok=True)
    with lease(root):
        # Admit only verified internal frame aliases in the live source.
        # Backup verification and restore still reject hardlinks.
        rows=_scan(root,skip={LOCK},allow_frame_links=True)
        if not (root/"profiles.sqlite3").is_file():
            raise ValueError("Expected managed workspace")
        ident=uuid.uuid4().hex
        with tempfile.TemporaryDirectory(prefix=".staging-",dir=store) as tmp:
            stage=Path(tmp)/ident;stage.mkdir()
            members={}
            names={name for name,_ in rows}
            total=0
            for name,size in rows:
                # A SQLite online-backup snapshot includes committed WAL pages.
                if any(name.endswith(".sqlite3"+suffix) and name[:-len(suffix)] in names
                       for suffix in ("-wal","-shm","-journal")):
                    continue
                if name==MANIFEST:
                    raise ValueError("Reserved backup manifest member")
                src,dst=root/name,stage/name
                if name.endswith(".sqlite3"):
                    dst.parent.mkdir(parents=True,exist_ok=True)
                    _sqlite(src,dst)
                    actual,digest=_hash(dst)
                    members[name]=dict(bytes=actual,sha256=digest)
                else:
                    members[name]=_copy_verified(src,dst,size)
                total+=members[name]["bytes"]
                if total>MAX_BYTES:
                    raise ValueError("Backup exceeds byte limit")
            manifest=dict(schema_version=1,id=ident,created=time.time(),members=members)
            data=canonical(manifest).encode()
            if len(data)>MAX_MANIFEST:
                raise ValueError("Backup manifest exceeds limit")
            (stage/MANIFEST).write_bytes(data)
            verify(stage)
            stage.rename(store/ident)
    return dict(id=ident,files=len(members),bytes=total)


def verify(path):
    path=Path(path)
    rows=dict(_scan(path))
    if MANIFEST not in rows or rows[MANIFEST]>MAX_MANIFEST:
        raise ValueError("Invalid backup manifest")
    from .app_service import unique_fields
    raw=json.loads((path/MANIFEST).read_bytes(),object_pairs_hook=unique_fields)
    if (type(raw) is not dict or set(raw)!={"schema_version","id","created","members"} or
            type(raw["schema_version"]) is not int or raw["schema_version"]!=1 or type(raw["id"]) is not str or not ID.fullmatch(raw["id"]) or
            path.name!=raw["id"] or type(raw["created"]) not in (int,float) or
            not 0<raw["created"]<1e11 or type(raw["members"]) is not dict):
        raise ValueError("Invalid backup identity")
    members=raw["members"]
    if set(members)!=set(rows)-{MANIFEST} or "profiles.sqlite3" not in members or LOCK in members:
        raise ValueError("Backup file set differs")
    for name,entry in members.items():
        _safe_name(name)
        if (type(entry) is not dict or set(entry)!={"bytes","sha256"} or
                type(entry["bytes"]) is not int or entry["bytes"]!=rows[name] or
                type(entry["sha256"]) is not str or not DIGEST.fullmatch(entry["sha256"]) or
                _hash(path/name)!=(entry["bytes"],entry["sha256"])):
            raise ValueError("Backup member checksum differs")
    return raw


def restore(path,destination):
    path,destination=Path(path),Path(destination)
    _separate(path,destination)
    if destination.exists() or destination.is_symlink():
        raise ValueError("Restore requires a new destination")
    manifest=verify(path)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".restore-",dir=destination.parent) as tmp:
        stage=Path(tmp)/"workspace";stage.mkdir()
        for name,entry in manifest["members"].items():
            _copy_verified(path/name,stage/name,entry["bytes"],entry["sha256"])
        for name in manifest["members"]:
            if name.endswith(".sqlite3"):
                with closing(sqlite3.connect((stage/name).resolve().as_uri()+"?mode=ro",uri=True)) as db:
                    if db.execute("PRAGMA quick_check").fetchall()!=[("ok",)]:
                        raise ValueError("Restored SQLite integrity check failed")
        if destination.exists():
            raise ValueError("Restore destination exists")
        stage.rename(destination)
    return dict(id=manifest["id"],restored=True,files=len(manifest["members"]))


def retention(store,*,keep=3):
    if type(keep) is not int or not 1<=keep<=100:
        raise ValueError("Keep at least one backup")
    store=Path(store)
    if store.is_symlink() or not store.is_dir():
        raise ValueError("Invalid backup store")
    rows=[]
    for index,path in enumerate(store.iterdir()):
        if index>=1000:
            raise ValueError("Backup store entry limit exceeded")
        if ID.fullmatch(path.name):
            manifest=verify(path)
            rows.append((manifest["created"],manifest["id"]))
    rows.sort(reverse=True)
    return dict(keep=[ident for _,ident in rows[:keep]],eligible=[ident for _,ident in rows[keep:]],
                deleted=[],automatic=False)
