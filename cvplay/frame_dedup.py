"""Explicit, profile-local deduplication of immutable completed session frames.

The original recording paths and PNG bytes never change. Hardlinks are confined
to matching digest-named frames within one managed profile. Stop all external
CLI writers before maintenance; the workspace lease protects managed service
writers. A failed operation may have completed some independent replacements;
recompute the plan, never automatically retry.
"""
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import os
import sqlite3
import time
import uuid

from .storage import canonical
from .workspace_storage import lease,_scan,_hash,_managed_frame,_dedup_temp,LOCK,MAX_FILES
from .replay import _frame
from . import windows_storage_metadata as metadata


def _identity(path):
    info=path.lstat()
    return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_mode,info.st_uid,info.st_gid,
            metadata.fingerprint(path,info))


def _plan(root):
    from .app_knowledge import KnowledgeDashboard
    files=dict(_scan(root,skip={LOCK},allow_frame_links=True))
    if "profiles.sqlite3" not in files:
        raise ValueError("Expected managed workspace")
    with closing(sqlite3.connect((root/"profiles.sqlite3").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        ids={row[0] for row in db.execute("SELECT id FROM profiles LIMIT ?",(MAX_FILES+1,))}
    if len(ids)>MAX_FILES:
        raise ValueError("Managed profile inventory exceeds limit")
    groups=defaultdict(list)
    skipped=0
    metadata_unverified=0
    complete=0
    verified=0
    for name in sorted(files):
        parts=Path(name).parts
        if (len(parts)!=5 or parts[0]!="profiles" or parts[1] not in ids or parts[2]!="sessions"
                or parts[4]!="events.jsonl"):
            continue
        path=(root/name).parent
        try:
            events=KnowledgeDashboard._events(path)
            if (not KnowledgeDashboard._complete(events)
                    or sum(e["event"]=="session_start" for e in events)!=1
                    or sum(e["event"]=="session_end" for e in events)!=1
                    or sum(e["event"]=="initial_observation" for e in events)!=1):
                skipped+=1
                continue
            refs={digest for event in events for digest in KnowledgeDashboard._refs(event)}
            if any(path.joinpath(digest+".png").relative_to(root).as_posix() not in files for digest in refs):
                skipped+=1
                continue
            staged=[]
            for digest in sorted(refs):
                filename=digest+".png"
                data=_frame(path,filename,digest)
                frame=path/filename
                relative=frame.relative_to(root).as_posix()
                scope=_managed_frame(relative)
                if scope!=(parts[1],digest) or len(data)!=files[relative]:
                    raise ValueError("Frame inventory differs")
                identity=_identity(frame)
                if identity[1]<=0 or identity[2]!=len(data):
                    raise ValueError("Frame file identity unavailable")
                staged.append((scope,relative,identity,frame.stat().st_nlink))
        except metadata.UnverifiedMetadata:
            metadata_unverified+=1
            skipped+=1
            continue
        except (ValueError,OSError):
            # Corrupt, unrecognized or incomplete recordings stay untouched.
            skipped+=1
            continue
        complete+=1
        verified+=len(staged)
        for scope,name,identity,links in staged:
            groups[scope].append((name,identity,links))
    replacements=[]
    duplicate_groups=0
    metadata_mismatch=0
    saved=0
    for scope,members in sorted(groups.items()):
        members.sort()
        identities=defaultdict(list)
        for name,identity,links in members:
            identities[identity[:2]].append((name,identity,links))
        if len(identities)<2:
            continue
        # Do not touch an inode with an alias outside this verified complete
        # group. The inventory has independently checked workspace link scope.
        if any(any(item[2]!=len(group) for item in group) for group in identities.values()):
            continue
        source,source_id,_=members[0]
        if (len({item[1][0] for item in members})!=1 or len({item[1][2] for item in members})!=1):
            continue
        if len({item[1][4:] for item in members})!=1:
            metadata_mismatch+=1
            continue
        targets=[(name,identity) for name,identity,_ in members if identity[:2]!=source_id[:2]]
        duplicate_groups+=1
        saved+=(len(identities)-1)*source_id[2]
        replacements.extend(dict(source=source,source_identity=list(source_id),target=name,
                                 target_identity=list(identity),digest=scope[1]) for name,identity in targets)
    # Include the exact file identities in the confirmation token, not just
    # aggregate bytes. The entire plan is rebuilt under the lease on apply.
    payload=dict(version=2,replacements=replacements)
    token=sha256(canonical(payload).encode()).hexdigest()
    return dict(plan=token,complete_sessions=complete,skipped_sessions=skipped,verified_frames=verified,
                duplicate_groups=duplicate_groups,replacements=len(replacements),
                metadata_unverified_sessions=metadata_unverified,metadata_mismatch_groups=metadata_mismatch,
                estimated_unique_file_bytes_saved=saved,automatic=False,deleted_sessions=0),replacements


def plan(root):
    root=Path(root)
    started=time.monotonic()
    with lease(root):
        summary,_=_plan(root)
    return dict(**summary,elapsed_seconds=time.monotonic()-started)


def apply(root,*,confirm):
    root=Path(root)
    if type(confirm) is not str or len(confirm)!=64:
        raise ValueError("Exact frame deduplication plan confirmation required")
    started=time.monotonic()
    with lease(root):
        summary,rows=_plan(root)
        if summary["plan"]!=confirm:
            raise ValueError("Frame deduplication plan changed; inspect it again")
        planned=time.monotonic()
        completed=0
        for row in rows:
            src,dst=root/row["source"],root/row["target"]
            temp=dst.parent/(".dedup-"+row["digest"]+"-"+uuid.uuid4().hex+".tmp")
            created=False
            try:
                if (_identity(src)!=tuple(row["source_identity"]) or _identity(dst)!=tuple(row["target_identity"])
                        or _hash(src)!=(row["source_identity"][2],row["digest"])
                        or _hash(dst)!=(row["target_identity"][2],row["digest"])):
                    raise ValueError("Frame changed during deduplication")
                os.link(src,temp)
                created=True
                if _identity(temp)!=tuple(row["source_identity"]) or _identity(dst)!=tuple(row["target_identity"]):
                    raise ValueError("Frame identity changed during deduplication")
                os.replace(temp,dst)
                completed+=1
            finally:
                if created and temp.exists():
                    temp.unlink()
        # Validate all resulting aliases and digests before claiming success.
        linked=time.monotonic()
        _scan(root,skip={LOCK},allow_frame_links=True)
        after,_=_plan(root)
        return dict(**summary,applied=True,completed_replacements=completed,
                    remaining_replacements=after["replacements"],new_plan=after["plan"],
                    elapsed_seconds=time.monotonic()-started,planning_seconds=planned-started,
                    replacement_seconds=linked-planned,verification_seconds=time.monotonic()-linked)


def recover(root):
    """Remove only verified interrupted-operation temporary aliases.

    Never unlink a recording frame or a temporary file with unique contents.
    Validate the full workspace before and after the explicit cleanup.
    """
    root=Path(root)
    with lease(root):
        rows=dict(_scan(root,skip={LOCK},allow_frame_links=True,allow_dedup_temps=True))
        temps=[]
        for name,size in rows.items():
            target=_dedup_temp(name)
            if target is None:
                continue
            scope,digest=_managed_frame(target)
            if target not in rows or rows[target]!=size or _hash(root/target)!=(size,digest):
                raise ValueError("Cannot verify interrupted deduplication target")
            if _hash(root/name)!=(size,digest):
                raise ValueError("Cannot verify interrupted deduplication alias")
            temps.append(name)
        for name in temps:
            (root/name).unlink()
        _scan(root,skip={LOCK},allow_frame_links=True)
        return dict(recovered_temporary_aliases=len(temps),deleted_sessions=0,automatic=False)
