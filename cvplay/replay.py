"""Bounded training-only visual experience, independent of champion evidence."""
from contextlib import closing
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import math
import random
import re
import sqlite3

from PIL import Image

from .actions import ActionCapabilities, ExtendedAction
from .core import Action, MAX_FRAME_BYTES
from .storage import canonical

SCHEMA_VERSION = 1
MAX_TRANSITIONS = 4096
MAX_BYTES = 64 * 1024 * 1024
MAX_BATCH = 32
MAX_LOG_BYTES = 8 * 1024 * 1024
MAX_EPISODE_STEPS = 1000
SESSION = re.compile(r"[a-f0-9]{32}")
DIGEST = re.compile(r"[a-f0-9]{64}")


@dataclass(frozen=True)
class Transition:
    session: str
    step: int
    before: bytes
    after: bytes
    action: str
    reward: float | None
    reward_source: str
    terminal: bool

    def describe(self):
        return dict(session=self.session, step=self.step, action=self.action,
                    before=hashlib.sha256(self.before).hexdigest(),
                    after=hashlib.sha256(self.after).hexdigest(), reward=self.reward,
                    reward_source=self.reward_source, terminal=self.terminal)


def _read(path, limit):
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Replay input must be a local recording")
    with path.open("rb") as f:
        data = f.read(limit+1)
    if len(data) > limit:
        raise ValueError("Replay input exceeds size limit")
    return data


def _frame(path, name, digest):
    if not isinstance(digest, str) or not DIGEST.fullmatch(digest) or name != digest+".png":
        raise ValueError("Replay frame identity mismatch")
    data = _read(path / name, MAX_FRAME_BYTES)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Replay frame checksum mismatch")
    with Image.open(BytesIO(data)) as im:
        if im.format != "PNG" or im.mode != "RGB" or not 1 <= im.width <= 1280 or not 1 <= im.height <= 960:
            raise ValueError("Invalid replay image")
        im.load()
    return data


def _scope(profile, capabilities):
    with closing(profile.connect()) as db:
        row = db.execute("SELECT value FROM metadata WHERE key='environment'").fetchone()
    if not row or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", row[0]):
        raise ValueError("Replay requires a bound environment")
    if row[0] not in ("stages", "gates", "targets", "markers", "anchors", "moving", "tictactoe", "platformer", "workshop", "neural-chain", "actor-challenge"):
        raise ValueError("Replay v1 supports offline reference profiles only")
    if not isinstance(capabilities, ActionCapabilities):
        raise ValueError("Invalid replay capabilities")
    return dict(schema_version=SCHEMA_VERSION, environment=row[0], capabilities=capabilities.describe())


def _caps(raw):
    if not isinstance(raw, dict):
        raise ValueError("Invalid replay scope")
    try:
        caps = ActionCapabilities(tuple(raw["keys"]), tuple(raw["extended"]), tuple(raw["buttons"]))
    except (KeyError, TypeError) as exc:
        raise ValueError("Invalid replay scope") from exc
    if caps.describe() != raw:
        raise ValueError("Invalid replay scope")
    return caps


def _action(key, caps):
    if not isinstance(key, str) or len(key) > 1024:
        raise ValueError("Invalid replay action")
    action = ExtendedAction.parse(json.loads(key[10:])) if key.startswith("action-v2:") else Action(key)
    caps.authorize(action)
    if action.key != key:
        raise ValueError("Noncanonical replay action")
    return action


def _validate_reward(reward, source, terminal):
    if reward is not None and (type(reward) not in (int, float) or not math.isfinite(reward)):
        raise ValueError("Invalid replay reward")
    if source not in ("native", "visual_proxy") or type(terminal) is not bool:
        raise ValueError("Invalid replay provenance")


def _episode(profile, session):
    if not isinstance(session, str) or not SESSION.fullmatch(session):
        raise ValueError("Invalid session identity")
    path = profile.root / "sessions" / session
    events = [json.loads(line) for line in _read(path / "events.jsonl", MAX_LOG_BYTES).splitlines()]
    if not events or any(not isinstance(e, dict) for e in events):
        raise ValueError("Invalid replay recording")
    config = [e for e in events if e.get("event") == "configuration"]
    if len(config) != 1 or config[0].get("mode") != "train" or config[0].get("learn") is not True:
        raise ValueError("Only explicit training recordings can enter replay")
    config = config[0]
    caps = _caps(config.get("action_capabilities"))
    scope = _scope(profile, caps)
    if config.get("replay_scope") != scope or config.get("temporal_samples") or config.get("objective"):
        raise ValueError("Replay recording scope differs or is unsupported")
    if events[-1].get("event") != "session_end" or any(e.get("event") == "session_error" for e in events):
        raise ValueError("Only completed recordings can enter replay")
    action_events = [e for e in events if e.get("event") in ("action_request", "action_result")]
    if any(e["event"] != ("action_request" if i % 2 == 0 else "action_result") for i,e in enumerate(action_events)):
        raise ValueError("Invalid replay action event ordering")
    requests = action_events[::2]
    outcomes = action_events[1::2]
    n = len(requests)
    if not 1 <= n <= MAX_EPISODE_STEPS or len(outcomes) != n or events[-1].get("steps") != n:
        raise ValueError("Incomplete replay trajectory")
    with closing(profile.connect()) as db:
        evidence = db.execute("SELECT step,before_hash,after_hash,key,reward,reward_source FROM evidence WHERE session=? ORDER BY step LIMIT ?",
                              (session, MAX_EPISODE_STEPS+1)).fetchall()
    if len(evidence) != n:
        raise ValueError("Replay recording lacks matching training evidence")
    rows = []
    size = 0
    for i, (request, outcome, recorded) in enumerate(zip(requests, outcomes, evidence)):
        step, before, after, key, reward, source = recorded
        terminal = outcome.get("terminal")
        if (step != i or type(request.get("step")) is not int or type(outcome.get("step")) is not int or
                request.get("step") != i or outcome.get("step") != i or
                request.get("key") != key or outcome.get("reward") != reward or outcome.get("reward_source") != source):
            raise ValueError("Replay recording disagrees with training evidence")
        _action(key, caps)
        _validate_reward(reward, source, terminal)
        if terminal and i != n-1 or (i and before != evidence[i-1][2]):
            raise ValueError("Noncontiguous replay trajectory")
        first = _frame(path, request.get("before"), before)
        second = _frame(path, outcome.get("after"), after)
        size += len(first)+len(second)+len(key)+256
        if size > MAX_BYTES:
            raise ValueError("Trajectory exceeds replay byte budget")
        rows.append(Transition(session, i, first, second, key, reward, source, terminal))
    if events[-1].get("terminal") is not rows[-1].terminal:
        raise ValueError("Replay terminal status mismatch")
    return scope, rows, size


def _recorded_terminals(profile,session):
    if not isinstance(session,str) or not SESSION.fullmatch(session):
        raise ValueError("Invalid replay session")
    path = profile.root/"sessions"/session/"events.jsonl"
    events = [json.loads(line) for line in _read(path,MAX_LOG_BYTES).splitlines()]
    if not events or any(not isinstance(e,dict) for e in events) or events[-1].get("event")!="session_end" or any(e.get("event")=="session_error" for e in events):
        raise ValueError("Replay source recording is incomplete")
    config=[e for e in events if e.get("event")=="configuration"]
    if len(config)!=1 or config[0].get("mode")!="train" or config[0].get("learn") is not True:
        raise ValueError("Replay source is not training")
    rows=[e for e in events if e.get("event")=="action_result"]
    if not 1<=len(rows)<=MAX_EPISODE_STEPS or events[-1].get("steps")!=len(rows):
        raise ValueError("Replay source trajectory differs")
    values=[]
    for index,row in enumerate(rows):
        if type(row.get("step")) is not int or row["step"]!=index or type(row.get("terminal")) is not bool:
            raise ValueError("Invalid replay terminal evidence")
        if row["terminal"] and index!=len(rows)-1:
            raise ValueError("Premature replay terminal evidence")
        values.append(row["terminal"])
    if events[-1].get("terminal") is not values[-1]:
        raise ValueError("Replay terminal evidence differs")
    return values


class ReplayStore:
    """Atomic episode import, whole-episode FIFO eviction and seeded native sampling.

    The byte budget counts retained logical payloads, not SQLite page allocation.
    """
    def __init__(self, profile):
        self.profile = profile
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS scope (id INTEGER PRIMARY KEY CHECK(id=1), value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS episodes (
                    ordinal INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT UNIQUE NOT NULL,
                    steps INTEGER NOT NULL, bytes INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS transitions (
                    episode INTEGER NOT NULL REFERENCES episodes(ordinal) ON DELETE CASCADE,
                    step INTEGER NOT NULL, before BLOB NOT NULL, after BLOB NOT NULL,
                    action TEXT NOT NULL, reward REAL, source TEXT NOT NULL, terminal INTEGER NOT NULL,
                    PRIMARY KEY(episode,step));
            """)

    def connect(self):
        db = sqlite3.connect(self.profile.root / "replay.sqlite3", timeout=10)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def ingest(self, session):
        scope, rows, size = _episode(self.profile, session)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR IGNORE INTO scope VALUES (1,?)", (canonical(scope),))
            if db.execute("SELECT value FROM scope WHERE id=1").fetchone()[0] != canonical(scope):
                raise ValueError("Replay scope changed")
            if db.execute("SELECT 1 FROM episodes WHERE session=?", (session,)).fetchone():
                return False
            count, used = db.execute("SELECT COALESCE(SUM(steps),0),COALESCE(SUM(bytes),0) FROM episodes").fetchone()
            while count+len(rows) > MAX_TRANSITIONS or used+size > MAX_BYTES:
                old = db.execute("SELECT ordinal,steps,bytes FROM episodes ORDER BY ordinal LIMIT 1").fetchone()
                if old is None:
                    raise ValueError("Episode exceeds replay capacity")
                db.execute("DELETE FROM episodes WHERE ordinal=?", (old[0],))
                count -= old[1]
                used -= old[2]
            ident = db.execute("INSERT INTO episodes(session,steps,bytes) VALUES (?,?,?)",
                               (session,len(rows),size)).lastrowid
            db.executemany("INSERT INTO transitions VALUES (?,?,?,?,?,?,?,?)",
                           [(ident,t.step,t.before,t.after,t.action,t.reward,t.reward_source,int(t.terminal)) for t in rows])
        return True

    def status(self):
        with closing(self.connect()) as db:
            row = db.execute("SELECT value FROM scope WHERE id=1").fetchone()
            count, steps, size = db.execute("SELECT COUNT(*),COALESCE(SUM(steps),0),COALESCE(SUM(bytes),0) FROM episodes").fetchone()
            return dict(scope=json.loads(row[0]) if row else None, episodes=count, transitions=steps,
                        bytes=size, max_transitions=MAX_TRANSITIONS, max_bytes=MAX_BYTES)

    def sample(self, count, seed):
        if type(count) is not int or not 1 <= count <= MAX_BATCH or type(seed) is not int or not 0 <= seed <= 10**9:
            raise ValueError("Invalid replay sample parameters")
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            row = db.execute("SELECT value FROM scope WHERE id=1").fetchone()
            if row is None:
                return []
            scope = json.loads(row[0])
            caps = _caps(scope["capabilities"])
            if scope != _scope(self.profile, caps):
                raise ValueError("Replay scope changed")
            ids = db.execute("SELECT episode,step FROM transitions WHERE source='native' AND reward IS NOT NULL ORDER BY episode,step LIMIT ?",
                             (MAX_TRANSITIONS+1,)).fetchall()
            if len(ids) > MAX_TRANSITIONS:
                raise ValueError("Replay capacity exceeded")
            result = []
            terminal_cache = {}
            for episode, step in random.Random(seed).sample(ids, min(count,len(ids))):
                session,before,after,action,reward,source,terminal = db.execute(
                    "SELECT e.session,CASE WHEN length(t.before)<=? THEN t.before END,CASE WHEN length(t.after)<=? THEN t.after END,t.action,t.reward,t.source,t.terminal FROM transitions t JOIN episodes e ON e.ordinal=t.episode WHERE t.episode=? AND t.step=?",
                    (MAX_FRAME_BYTES,MAX_FRAME_BYTES,episode,step)).fetchone()
                _action(action,caps)
                _validate_reward(reward,source,bool(terminal))
                if terminal not in (0,1) or not isinstance(before,bytes) or not isinstance(after,bytes) or max(len(before),len(after))>MAX_FRAME_BYTES:
                    raise ValueError("Invalid stored replay transition")
                with closing(self.profile.connect()) as evidence_db:
                    recorded = evidence_db.execute("SELECT before_hash,after_hash,key,reward,reward_source FROM evidence WHERE session=? AND step=?", (session,step)).fetchone()
                if recorded != (hashlib.sha256(before).hexdigest(),hashlib.sha256(after).hexdigest(),action,reward,source):
                    raise ValueError("Stored replay transition disagrees with training evidence")
                if session not in terminal_cache:
                    terminal_cache[session] = _recorded_terminals(self.profile,session)
                original = terminal_cache[session]
                if type(step) is not int or not 0<=step<len(original) or bool(terminal) is not original[step]:
                    raise ValueError("Stored replay terminal disagrees with source recording")
                result.append(Transition(session,step,before,after,action,reward,source,bool(terminal)))
            return result
