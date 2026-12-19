"""Read-only, bounded workspace retention review.

Age/quantity policies identify recordings for operator review, not deletion
eligibility. Other research artifacts may reference arbitrary sessions and
frame hashes. Do not infer independence from an empty evidence table.
"""
from collections import defaultdict
from contextlib import closing
from pathlib import Path
import json
import math
import sqlite3
import time

from .workspace_storage import _scan,LOCK,ID


def _verified_route_pin_view(root, request):
    """Check one explicit candidate against an existing managed profile index."""
    from .discovery_candidate_route import MAX_BYTES, verify_candidate_route
    from .discovery_route_holdout import _read_local_artifact

    profile, path, digest, scope = request
    if type(profile) is not str or not ID.fullmatch(profile):
        raise ValueError("Invalid selected route-pin profile identifier")
    try:
        # The workspace scan checks local members before we enter this helper.
        # The caller selects stable trusted paths; these are not one FS snapshot.
        database = root / "profiles.sqlite3"
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=10)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            if db.execute("SELECT 1 FROM profiles WHERE id=?", (profile,)).fetchone() is None:
                raise ValueError("Unknown managed profile")
        data = _read_local_artifact(Path(path), MAX_BYTES)
        result = verify_candidate_route(root / "profiles" / profile, data,
                                        expected_digest=digest, expected_scope_sha256=scope)
        candidate = json.loads(result.data)
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, StopIteration, RecursionError, OverflowError):
        raise ValueError("Cannot verify selected route pins against the managed profile index") from None
    pins = dict.fromkeys((pin["session"] for pin in candidate["route_receipt"]["sources"]), "source")
    pins[candidate["offline_replay"]["trial"]] = "heldout_trial"
    return dict(profile=profile, candidate_sha256=result.digest, profile_index_evidence_matches=True,
                raw_recording_paths_verified=False, other_references="not_checked_for_other_references",
                identical_bytes_elsewhere_replace_pinned_path=False, review_bytes_basis="logical_paths",
                reclaimable_bytes=None, external_backup_bytes=None,
                pins=[dict(session=ident, role=role, inventory_status="not_seen")
                      for ident, role in pins.items()])


def plan(root,*,keep=10,days=30,now=None,route_pins=None):
    if (type(keep) is not int or not 1<=keep<=1000 or
            type(days) is not int or not 1<=days<=3650):
        raise ValueError("Invalid recording retention review limits")
    from .app_knowledge import KnowledgeDashboard
    root=Path(root)
    if route_pins is not None:
        if root.is_symlink():
            raise ValueError("Expected a stable local workspace for route-pin review")
        root=root.resolve(strict=True)
    now=time.time() if now is None else now
    if type(now) not in (int,float) or not math.isfinite(now) or now<0:
        raise ValueError("Invalid retention review time")
    rows=_scan(root,skip={LOCK},allow_frame_links=True)
    pin_view=_verified_route_pin_view(root,route_pins) if route_pins is not None else None
    by_session=defaultdict(list)
    for name,size in rows:
        parts=Path(name).parts
        if (len(parts)>=5 and parts[0]=="profiles" and ID.fullmatch(parts[1])
                and parts[2]=="sessions" and ID.fullmatch(parts[3])):
            by_session[parts[1],parts[3]].append((name,size))
    profiles=defaultdict(list)
    for (profile,session),files in by_session.items():
        path=root/"profiles"/profile/"sessions"/session
        log=path/"events.jsonl"
        complete=False
        modified=None
        if log.is_file():
            modified=log.stat().st_mtime
            try:
                complete=KnowledgeDashboard._complete(KnowledgeDashboard._events(path))
            except (ValueError,OSError):
                pass
        profiles[profile].append(dict(session=session,complete=complete,modified=modified,
                                      logical_bytes=sum(size for _,size in files)))
    summary=[]
    profile_limit=100
    review_total=0
    review_bytes=0
    protected_total=0
    for profile,sessions in sorted(profiles.items()):
        complete=sorted((r for r in sessions if r["complete"]),key=lambda r:(r["modified"],r["session"]),reverse=True)
        retained={r["session"] for r in complete[:keep]}
        reasons=defaultdict(int)
        review=[]
        for row in sessions:
            if not row["complete"]:
                reason="incomplete_or_unverified"
            elif row["session"] in retained:
                reason="recent_complete"
            elif row["modified"]>now-days*86400:
                reason="within_age_window"
            else:
                reason="older_complete_review_only"
                review.append(row)
            reasons[reason]+=1
        review.sort(key=lambda r:(r["modified"],r["session"]))
        count=len(review)
        size=sum(r["logical_bytes"] for r in review)
        review_total+=count
        review_bytes+=size
        protected_total+=len(sessions)
        shown=review[:20] if len(summary)<profile_limit else []
        if pin_view is not None and profile==pin_view["profile"]:
            inventory={row["session"] for row in sessions}
            reviewed={row["session"] for row in review}
            by_row={row["session"]:row for row in shown}
            for pin in pin_view["pins"]:
                ident=pin["session"]
                if ident in by_row:
                    by_row[ident]["verified_route_pin_role"]=pin["role"]
                    pin["inventory_status"]="listed_in_age_review"
                elif ident in reviewed:
                    pin["inventory_status"]="truncated_from_age_review"
                elif ident in inventory:
                    pin["inventory_status"]="not_in_age_review"
        if len(summary)<profile_limit:
            summary.append(dict(profile=profile,sessions=len(sessions),complete=len(complete),
                                review_count=count,review_logical_bytes=size,
                                classification=dict(reasons),review_sessions=shown,
                                review_truncated=count>20))
    result=dict(schema_version=1,keep_recent_complete=keep,older_than_days=days,
                sessions=protected_total,protected_sessions=protected_total,
                review_count=review_total,review_logical_bytes=review_bytes,
                profiles=summary,profile_directory_count=len(profiles),profiles_truncated=len(profiles)>profile_limit,
                delete_eligible=[],deleted=[],automatic=False,
                dependency_analysis_complete=False,
                diagnostic="Review only: raw recordings may be referenced by learning, replay, or research artifacts. No recording is authorized for deletion.")
    if pin_view is not None:
        result["verified_route_pin_view"]=pin_view
    return result
