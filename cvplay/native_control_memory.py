"""Opt-in native tap observations; no reward, causality or skill authority."""
from contextlib import closing
import json
import re

from .actions import ActionCapabilities
from .capture_region import validate_region
from .storage import canonical

MAX_SESSIONS = 256
MAX_TAPS = 32
MAX_SUMMARY_BYTES = 4096
MIN_TRIALS = 2


def control_scope(caps, region, environment):
    """Canonical identity of an existing native control ledger scope."""
    scope=dict(version=1,state="native-pooled-v1",capabilities=caps.describe(),
               capture_region=validate_region(region))
    # Preserve the exact existing Windows ledger key. Other platforms
    # use separate profile environments and explicit scope identities.
    if environment!="windows":
        scope["environment"]=environment
    return canonical(scope)


class ControlMemory:
    """Profile-local, exact capability and capture-scope observation summaries.

    Complete recorded sessions only. Each session contributes at most once;
    capacity is bounded without silently deleting operator data.
    """
    def __init__(self,profile,caps,region,*,environment="windows"):
        if type(caps) is not ActionCapabilities or not caps.keys or caps.buttons or set(caps.extended)-{"hold"}:
            raise ValueError("Invalid native control memory scope")
        from .native_backend import get_native_backend
        get_native_backend(environment)
        profile.check_environment(environment)
        self.profile=profile
        self.caps=caps
        self.scope=control_scope(caps,region,environment)

    def _validate(self,summary):
        if type(summary) is not dict or set(summary)-set(self.caps.keys):
            raise ValueError("Invalid native control observations")
        total=0
        for counts in summary.values():
            if (type(counts) not in (tuple,list) or len(counts)!=2 or
                    any(type(v) is not int for v in counts) or not 1<=counts[0]<=MAX_TAPS or
                    not 0<=counts[1]<=counts[0]):
                raise ValueError("Invalid native control observation counts")
            total+=counts[0]
        if total>MAX_TAPS:
            raise ValueError("Native control observation budget exceeded")
        return summary

    def inspect(self):
        """Read a consistent, bounded view of persisted data for this scope."""
        combined={}
        with closing(self.profile.connect()) as db:
            db.execute("BEGIN")
            present=db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_control_observations'").fetchone()
            total=db.execute("SELECT COUNT(*) FROM native_control_observations").fetchone()[0] if present else 0
            rows=db.execute("""SELECT CASE WHEN length(summary)<=? THEN summary END
                FROM native_control_observations WHERE scope=? ORDER BY session LIMIT ?""",
                (MAX_SUMMARY_BYTES,self.scope,MAX_SESSIONS+1)).fetchall() if present else []
        if total>MAX_SESSIONS or len(rows)>MAX_SESSIONS:
            raise ValueError("Native control memory exceeds budget")
        for (raw,) in rows:
            if raw is None:
                raise ValueError("Native control summary exceeds budget")
            for key,(trials,changes) in self._validate(json.loads(raw)).items():
                a,b=combined.get(key,(0,0))
                combined[key]=(a+trials,b+changes)
        return dict(scope=json.loads(self.scope),matching_sessions=len(rows),profile_sessions=total,
                    capacity_remaining=MAX_SESSIONS-total,observations=combined,
                    eligible_keys=[key for key,counts in sorted(combined.items()) if hint_score(counts)>0],
                    causal=False,reward_inferred=False,promotion=False)

    def load(self):
        return self.inspect()["observations"]

    def commit(self,session,summary):
        if type(session) is not str or re.fullmatch(r"[a-f0-9]{32}",session) is None:
            raise ValueError("Invalid native control observation session")
        summary=self._validate(summary)
        if not summary:
            return "empty"
        raw=canonical(summary)
        if len(raw.encode())>MAX_SUMMARY_BYTES:
            raise ValueError("Native control summary exceeds budget")
        with closing(self.profile.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS native_control_observations(
                session TEXT PRIMARY KEY,scope TEXT NOT NULL,summary TEXT NOT NULL)""")
            old=db.execute("SELECT scope,summary FROM native_control_observations WHERE session=?",(session,)).fetchone()
            if old:
                if tuple(old)!=(self.scope,raw):
                    raise ValueError("Native control session already recorded with different evidence")
                return "already_committed"
            count=db.execute("SELECT COUNT(*) FROM native_control_observations").fetchone()[0]
            if count>=MAX_SESSIONS:
                return "capacity"
            db.execute("INSERT INTO native_control_observations VALUES (?,?,?)",(session,self.scope,raw))
        return "committed"


def hint_score(counts):
    """Minimum repeated evidence before a hint affects an exploration tie."""
    trials,changes=counts
    return changes/trials if trials>=MIN_TRIALS and changes*3>=trials*2 else 0.
