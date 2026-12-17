"""Read-only, profile-scoped knowledge and recording inspection.

The viewer checks frame integrity for display, not native reward authenticity.
Operator catalog validation creates no evidence, versions or approvals.
"""
import base64
from contextlib import closing
from io import BytesIO
import json
import math
import os
import sqlite3

from PIL import Image

from .app_profiles import IDENT,parse_caps
from .core import Skill
from .reactive import freeze
from .replay import DIGEST,MAX_LOG_BYTES,_frame,_read

MAX_SESSIONS=100
MAX_SCAN=10000
PAGE_SIZE=100
MAX_EVENTS=4096
MAX_CATALOG=32
MAX_SKILL_BYTES=16384
FRAME_FIELDS=("frame","before","after")
TIMELINE_FIELDS=("event","elapsed","step","frame","before","after","key","action",
                 "source","decision_policy","frame_changed","visual_causal","session_telemetry","reward","reward_source","reward_known","reward_authority","offline_reward_observed","learning_staged","terminal","terminal_source",
                 "reason","mode","steps","error_type","hypothesis","model_calls",
                 "http_requests","native_evidence","learn","utc","stop","schema_version","app_version",
                 "workflow","environment","network_authorized","learning_authorized","learning_variant","learning_snapshot","split","arm","target_window","reasoning_config","model_intent","revalidation","request_window_ms","model_revalidation",
                 "geometry","capture","stage","error_code","diagnostic","traceback_frames","recording_complete","cleanup_errors","batch_id","episode","seed",
                 "attempted_events","accepted_events","rejected_events","cursor_verified_moves",
                 "completed","game_delivery_verified","native_dispatch","last_native_dispatch")


class KnowledgeDashboard:
    def __init__(self,profiles):
        self.profiles=profiles

    def _profile(self,ident):
        info=self.profiles.get(ident)
        path=self.profiles._path(ident)
        caps=parse_caps({key:info["capabilities"][key] for key in ("keys","extended","buttons")})
        return path,caps

    @staticmethod
    def _db(path):
        db=sqlite3.connect((path/"knowledge.sqlite3").resolve().as_uri()+"?mode=ro",uri=True,timeout=10)
        db.execute("PRAGMA query_only=ON")
        return db

    @staticmethod
    def _skill(raw,caps):
        if not isinstance(raw,str) or len(raw.encode())>MAX_SKILL_BYTES:
            raise ValueError("Skill exceeds viewer budget")
        skill=Skill.parse(json.loads(raw))
        caps.authorize(skill.action)
        return skill.to_dict()

    def discovery_checkpoint(self,ident,job=None):
        path,_=self._profile(ident)
        from .discovery_checkpoints import DiscoveryCheckpoints
        with closing(self._db(path)) as db:
            return (DiscoveryCheckpoints.summaries(db) if job is None else
                    DiscoveryCheckpoints.read(db,job))

    def overview(self,ident):
        path,caps=self._profile(ident)
        game=self.profiles.get(ident)["game"]
        from .live_learning import read_overview
        with closing(self._db(path)) as db:
            db.execute("BEGIN")
            live_learning,live_rules=read_overview(db,game,caps)
            mixed_learning,mixed_rules=read_overview(db,game,caps,variant="mixed-v2")
            versions=db.execute("SELECT id,score,baseline,created FROM versions ORDER BY id DESC LIMIT 50").fetchall()
            candidate_rows=db.execute("""SELECT CASE WHEN length(CAST(skill AS BLOB))<=? THEN skill END,
                    SUM(CASE WHEN reward>0 THEN 1 ELSE 0 END)
                FROM evidence WHERE skill IS NOT NULL AND reward_source='native'
                GROUP BY skill HAVING SUM(CASE WHEN reward>0 THEN 1 ELSE 0 END)>=1
                AND SUM(CASE WHEN reward<=0 THEN 1 ELSE 0 END)=0
                ORDER BY skill LIMIT ?""",(MAX_SKILL_BYTES,MAX_CATALOG)).fetchall()
            evidence=db.execute("""SELECT session,step,before_hash,after_hash,substr(key,1,1024),
                substr(hypothesis,1,1000),reward,reward_source FROM evidence
                ORDER BY rowid DESC LIMIT 50""").fetchall()
        return dict(champion=versions[0][0] if versions else None,live_learning=live_learning,live_learning_rules=live_rules,
                    mixed_live_learning=mixed_learning,mixed_live_learning_rules=mixed_rules,
                    versions=[dict(id=i,score=s,baseline=b,created=c) for i,s,b,c in versions],
                    candidates=[dict(skill=self._skill(raw,caps),positive_native_count=n) for raw,n in candidate_rows],
                    evidence=[dict(zip(("session","step","before","after","key","hypothesis","reward","reward_source"),row)) for row in evidence],
                    limits=dict(versions=50,candidates=MAX_CATALOG,evidence=50),
                    promotion=False)

    def version(self,ident,version):
        if type(version) is not int or not 1<=version<=2**31-1:
            raise ValueError("Invalid version")
        path,caps=self._profile(ident)
        with closing(self._db(path)) as db:
            row=db.execute("""SELECT CASE WHEN length(CAST(v.skills AS BLOB))<=? THEN v.skills END,
                v.score,v.baseline,CASE WHEN length(CAST(e.details AS BLOB))<=262144 THEN e.details END
                FROM versions v LEFT JOIN version_events e ON v.id=e.version WHERE v.id=?""",
                (100*MAX_SKILL_BYTES,version)).fetchone()
        if row is None:
            raise KeyError("Unknown version")
        if not isinstance(row[0],str):
            raise ValueError("Version exceeds viewer budget")
        raw=json.loads(row[0])
        if not isinstance(raw,list) or len(raw)>100:
            raise ValueError("Invalid version catalog")
        from .storage import canonical
        skills=[self._skill(canonical(item),caps) for item in raw]
        return dict(id=version,skills=skills,score=row[1],baseline=row[2],
                    details=json.loads(row[3]) if row[3] else None,promotion=False)

    def validate_catalog(self,ident,body):
        if set(body)!={"skills"} or type(body["skills"]) is not list or not 1<=len(body["skills"])<=MAX_CATALOG:
            raise ValueError("Invalid operator catalog")
        _,caps=self._profile(ident)
        frozen=freeze([Skill.parse(item) for item in body["skills"]],caps)
        return dict(skills=[s.to_dict() for s in frozen],authority="operator-candidate",
                    native_evidence=False,promotion=False)

    def sessions(self,ident):
        root,_=self._profile(ident)
        directory=root/"sessions"
        if directory.is_symlink():
            raise ValueError("Invalid sessions directory")
        if not directory.exists():
            return dict(sessions=[],truncated=False)
        if not directory.is_dir():
            raise ValueError("Invalid sessions directory")
        rows=[]
        truncated=False
        with os.scandir(directory) as entries:
            for index,entry in enumerate(entries):
                if index>=MAX_SCAN:
                    truncated=True
                    break
                if IDENT.fullmatch(entry.name) and entry.is_dir(follow_symlinks=False):
                    rows.append(dict(id=entry.name,modified=entry.stat(follow_symlinks=False).st_mtime))
        rows.sort(key=lambda row:(row["modified"],row["id"]),reverse=True)
        return dict(sessions=rows[:MAX_SESSIONS],truncated=truncated or len(rows)>MAX_SESSIONS)

    def _session(self,ident,session):
        if type(session) is not str or IDENT.fullmatch(session) is None:
            raise KeyError("Unknown recording")
        root,_=self._profile(ident)
        path=root/"sessions"/session
        if path.parent.is_symlink() or path.is_symlink() or not path.is_dir() or path.resolve().parent!=path.parent.resolve():
            raise KeyError("Unknown recording")
        return path

    @staticmethod
    def _events(path):
        data=_read(path/"events.jsonl",MAX_LOG_BYTES)
        lines=data.splitlines()
        if not lines or len(lines)>MAX_EVENTS:
            raise ValueError("Recording exceeds timeline budget")
        events=[json.loads(line) for line in lines]
        if any(not isinstance(e,dict) or not isinstance(e.get("event"),str) or
               type(e.get("elapsed")) not in (int,float) or not math.isfinite(e["elapsed"]) or e["elapsed"]<0
               for e in events):
            raise ValueError("Invalid recording event")
        if any(a["elapsed"]>b["elapsed"] for a,b in zip(events,events[1:])):
            raise ValueError("Recording times out of order")
        return events

    @staticmethod
    def _complete(events):
        if events[0]["event"]!="session_start" or events[-1]["event"]!="session_end" or any(
                e["event"] in ("session_error","action_skipped") for e in events):
            return False
        actions=[e for e in events if e["event"] in ("action_request","action_result")]
        return (len(actions)%2==0 and type(events[-1].get("steps")) is int and events[-1]["steps"]==len(actions)//2 and
                all(e["event"]==("action_request" if i%2==0 else "action_result") and
                    type(e.get("step")) is int and e["step"]==i//2 for i,e in enumerate(actions)))

    @staticmethod
    def _refs(event):
        return [value[:-4] for field in FRAME_FIELDS if isinstance((value:=event.get(field)),str)
                and value.endswith(".png") and DIGEST.fullmatch(value[:-4])]

    def timeline(self,ident,session,page):
        if type(page) is not int or not 0<=page<=MAX_EVENTS//PAGE_SIZE:
            raise ValueError("Invalid timeline page")
        path=self._session(ident,session)
        events=self._events(path)
        start=page*PAGE_SIZE
        if start>=len(events):
            raise KeyError("Unknown timeline page")
        output=[]
        from .storage import canonical
        for e in events[start:start+PAGE_SIZE]:
            # Preserve provenance and unknown values; never trust an event as
            # executable input. Bound the returned fields independently.
            row={k:e[k] for k in TIMELINE_FIELDS if k in e}
            if len(canonical(row).encode())>16384:
                raise ValueError("Timeline event exceeds viewer budget")
            row["frames"]=self._refs(e)
            output.append(row)
        return dict(session=session,page=page,page_size=PAGE_SIZE,total=len(events),
                    complete_recording=self._complete(events),native_evidence_verified=False,
                    events=output)

    def frame(self,ident,session,digest):
        if type(digest) is not str or DIGEST.fullmatch(digest) is None:
            raise KeyError("Unknown frame")
        path=self._session(ident,session)
        if not any(digest in self._refs(e) for e in self._events(path)):
            raise KeyError("Frame is not referenced by recording")
        data=_frame(path,digest+".png",digest)
        with Image.open(BytesIO(data)) as im:
            size=list(im.size)
            im.thumbnail((640,480))
            buffer=BytesIO()
            im.save(buffer,format="JPEG",quality=65)
        preview=buffer.getvalue()
        if len(preview)>256*1024:
            raise ValueError("Frame preview exceeds budget")
        return dict(digest=digest,dimensions=size,preview_jpeg=base64.b64encode(preview).decode("ascii"),
                    checksum_verified=True,native_evidence_verified=False)
