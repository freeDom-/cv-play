"""Read-only, bounded workspace retention review.

Age/quantity policies identify recordings for operator review, not deletion
eligibility. Other research artifacts may reference arbitrary sessions and
frame hashes. Do not infer independence from an empty evidence table.
"""
from collections import defaultdict
from pathlib import Path
import math
import time

from .workspace_storage import _scan,LOCK,ID


def plan(root,*,keep=10,days=30,now=None):
    if (type(keep) is not int or not 1<=keep<=1000 or
            type(days) is not int or not 1<=days<=3650):
        raise ValueError("Invalid recording retention review limits")
    from .app_knowledge import KnowledgeDashboard
    root=Path(root)
    now=time.time() if now is None else now
    if type(now) not in (int,float) or not math.isfinite(now) or now<0:
        raise ValueError("Invalid retention review time")
    rows=_scan(root,skip={LOCK},allow_frame_links=True)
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
        if len(summary)<profile_limit:
            summary.append(dict(profile=profile,sessions=len(sessions),complete=len(complete),
                                review_count=count,review_logical_bytes=size,
                                classification=dict(reasons),review_sessions=review[:20],
                                review_truncated=count>20))
    return dict(schema_version=1,keep_recent_complete=keep,older_than_days=days,
                sessions=protected_total,protected_sessions=protected_total,
                review_count=review_total,review_logical_bytes=review_bytes,
                profiles=summary,profile_directory_count=len(profiles),profiles_truncated=len(profiles)>profile_limit,
                delete_eligible=[],deleted=[],automatic=False,
                dependency_analysis_complete=False,
                diagnostic="Review only: raw recordings may be referenced by learning, replay, or research artifacts. No recording is authorized for deletion.")
