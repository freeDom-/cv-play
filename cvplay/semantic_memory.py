"""Persistent, scoped visual abstractions from verified offline training.

Approximate descriptors index observations, not game-state identities.
Stored associations are descriptive candidate evidence only. No new
native rewards, champion evidence or input authority are produced.
"""
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3

from PIL import Image, __version__ as pillow_version

from .actions import capabilities_for
from .core import Observation, MAX_FRAME_BYTES
from .knowledge_library import environments
from .long_horizon import _sequence
from .novelty import fingerprint
from .relative import regions
from .relational_learning import scene_descriptor
from .replay import _episode, _action, _read, SESSION, DIGEST
from .storage import canonical

MAX_EPISODES = 128
MAX_TRANSITIONS = 4096
MAX_BYTES = 8 * 1024 * 1024
MAX_ENTRY_BYTES = 512 * 1024
MAX_QUERY_RESULTS = 32
MAX_QUERY_OUTCOMES = 16


def digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def describe(png):
    if type(png) is not bytes or not 1 <= len(png) <= MAX_FRAME_BYTES:
        raise ValueError("Invalid visual memory image")
    with Image.open(BytesIO(png)) as image:
        if image.format != "PNG" or image.mode != "RGB" or not 1 <= image.width <= 1280 or not 1 <= image.height <= 960:
            raise ValueError("Invalid visual memory RGB image")
        image.load()
    obs = Observation(png,0.)
    scene = scene_descriptor(regions(obs))
    return dict(exact=obs.digest, spatial=fingerprint(obs),
                relational=digest(scene), descriptor=scene)


def _identity(png):
    result = describe(png)
    return [result[k] for k in ("exact","spatial","relational")]


def _scope(game):
    games = environments()
    if type(game) is not str or game not in games:
        raise ValueError("Visual memory requires a registered offline environment")
    return dict(version=1,game=game,capabilities=capabilities_for(games[game]).describe(),
                renderer=pillow_version,representation="spatial-8x6+region-relations-v1")


def _separate(source,destination):
    a,b=Path(source).resolve(),Path(destination).resolve()
    if a==b or a in b.parents or b in a.parents:
        raise ValueError("Visual memory must be separate from source profile")


class ReadOnlySource:
    def __init__(self,root):
        self.root=Path(root)
        if self.root.is_symlink() or (self.root/"sessions").is_symlink():
            raise ValueError("Visual memory source must be local")

    def connect(self):
        path=self.root/"knowledge.sqlite3"
        if path.is_symlink() or not path.is_file():
            raise ValueError("Visual memory requires an existing training profile")
        db=sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=10)
        db.execute("PRAGMA query_only=ON")
        return db


def _entry(source, session):
    if type(session) is not str or not SESSION.fullmatch(session):
        raise ValueError("Invalid visual memory session")
    source=ReadOnlySource(source)
    if (source.root/"sessions"/session).is_symlink():
        raise ValueError("Visual memory session must be local")
    scope,rows,_=_episode(source,session)
    _sequence(rows)
    expected=_scope(scope["environment"])
    if expected["capabilities"]!=scope["capabilities"] or rows[0].step!=0:
        raise ValueError("Visual memory scope differs")
    output=[]
    before=_identity(rows[0].before)
    for row in rows:
        after=_identity(row.after)
        output.append([before,row.action,after,row.reward,row.terminal])
        before=after
    return expected,dict(session=session,transitions=output)


def _validate(payload,caps):
    if (type(payload) is not dict or set(payload)!={"session","transitions"}
            or type(payload["session"]) is not str or not SESSION.fullmatch(payload["session"])
            or type(payload["transitions"]) is not list or not 1<=len(payload["transitions"])<=1000):
        raise ValueError("Invalid visual memory episode")
    previous=None
    for i,row in enumerate(payload["transitions"]):
        if type(row) is not list or len(row)!=5:
            raise ValueError("Invalid visual memory transition")
        before,key,after,reward,terminal=row
        if (any(type(x) is not list or len(x)!=3 or any(type(v) is not str or not DIGEST.fullmatch(v) for v in x)
                for x in (before,after)) or (previous is not None and before!=previous)
                or type(reward) not in (int,float) or not -1e6<=reward<=1e6
                or type(terminal) is not bool or terminal and i!=len(payload["transitions"])-1):
            raise ValueError("Invalid visual memory transition evidence")
        _action(key,caps)
        previous=after


class VisualMemory:
    def __init__(self,root):
        self.root=Path(root)
        self.path=self.root/"visual-memory.sqlite3"

    def _connect(self,write=False):
        if self.root.is_symlink() or self.path.is_symlink():
            raise ValueError("Visual memory requires local files")
        if any((p/"knowledge.sqlite3").exists() for p in (self.root,*self.root.resolve().parents)):
            raise ValueError("Visual memory must be separate from game profiles")
        if write:
            self.root.mkdir(parents=True,exist_ok=True)
            return sqlite3.connect(self.path,timeout=10)
        if not self.path.is_file():
            raise ValueError("Visual memory does not exist")
        db=sqlite3.connect(self.path.resolve().as_uri()+"?mode=ro",uri=True,timeout=10)
        db.execute("PRAGMA query_only=ON")
        return db

    def _load(self,db):
        from .replay import _caps
        row=db.execute("SELECT CASE WHEN length(value)<=16384 THEN value END FROM scope WHERE id=1").fetchone()
        if row is None or not isinstance(row[0],str):
            raise ValueError("Missing visual memory scope")
        scope=json.loads(row[0])
        if type(scope) is not dict or scope!=_scope(scope.get("game")) or canonical(scope)!=row[0]:
            raise ValueError("Visual memory scope or renderer changed")
        caps=_caps(scope["capabilities"])
        count,size=db.execute("SELECT COUNT(*),COALESCE(SUM(length(CAST(data AS BLOB))),0) FROM episodes").fetchone()
        if count>MAX_EPISODES or size>MAX_BYTES:
            raise ValueError("Visual memory capacity exceeded")
        rows=db.execute("SELECT session,identity,checksum,CASE WHEN length(CAST(data AS BLOB))<=? THEN data END FROM episodes ORDER BY session LIMIT ?",
                        (MAX_ENTRY_BYTES,MAX_EPISODES+1)).fetchall()
        if len(rows)>MAX_EPISODES:
            raise ValueError("Visual memory episode capacity exceeded")
        episodes=[]
        steps=size=0
        for session,identity,checksum,raw in rows:
            if not isinstance(raw,str) or sha256(raw.encode()).hexdigest()!=checksum:
                raise ValueError("Visual memory checksum differs")
            payload=json.loads(raw)
            _validate(payload,caps)
            if canonical(payload)!=raw or payload["session"]!=session or digest(payload["transitions"])!=identity:
                raise ValueError("Visual memory episode identity differs")
            steps+=len(payload["transitions"])
            size+=len(raw.encode())
            if steps>MAX_TRANSITIONS or size>MAX_BYTES:
                raise ValueError("Visual memory capacity exceeded")
            episodes.append(payload)
        return scope,episodes,steps,size

    def ingest(self,source,session):
        _separate(source,self.root)
        scope,payload=_entry(source,session)
        from .replay import _caps
        _validate(payload,_caps(scope["capabilities"]))
        raw=canonical(payload)
        if len(raw.encode())>MAX_ENTRY_BYTES:
            raise ValueError("Visual memory episode exceeds byte budget")
        identity=digest(payload["transitions"])
        checksum=sha256(raw.encode()).hexdigest()
        with closing(self._connect(True)) as db,db:
            db.execute("CREATE TABLE IF NOT EXISTS scope (id INTEGER PRIMARY KEY CHECK(id=1),value TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS episodes (session TEXT PRIMARY KEY,identity TEXT UNIQUE NOT NULL,checksum TEXT NOT NULL,data TEXT NOT NULL)")
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR IGNORE INTO scope VALUES (1,?)",(canonical(scope),))
            actual,episodes,steps,size=self._load(db)
            if actual!=scope:
                raise ValueError("Visual memory environment differs")
            existing=db.execute("SELECT checksum FROM episodes WHERE session=?",(session,)).fetchone()
            if existing is not None:
                if existing[0]!=checksum:
                    raise ValueError("Visual memory session changed")
                return dict(imported=False,reason="existing-session",session=session,identity=identity)
            if db.execute("SELECT 1 FROM episodes WHERE identity=?",(identity,)).fetchone():
                return dict(imported=False,reason="duplicate-trajectory",session=session,identity=identity)
            if len(episodes)>=MAX_EPISODES or steps+len(payload["transitions"])>MAX_TRANSITIONS or size+len(raw.encode())>MAX_BYTES:
                raise ValueError("Visual memory capacity exceeded; use a new store")
            db.execute("INSERT INTO episodes VALUES (?,?,?,?)",(session,identity,checksum,raw))
        return dict(imported=True,session=session,identity=identity,transitions=len(payload["transitions"]))

    def snapshot(self):
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            scope,episodes,steps,size=self._load(db)
        return scope,episodes,steps,size

    def status(self):
        scope,episodes,steps,size=self.snapshot()
        states=[set() for _ in range(3)]
        for ep in episodes:
            for before,_,after,_,_ in ep["transitions"]:
                for frame in (before,after):
                    for bucket,key in zip(states,frame):
                        bucket.add(key)
        return dict(scope=scope,episodes=len(episodes),transitions=steps,bytes=size,
                    unique_states=dict(zip(("exact","spatial","relational"),map(len,states))),
                    snapshot_sha256=digest(dict(scope=scope,episodes=episodes)),
                    native_authority=False,action_authority=False,promotion=False)

    def query(self,png,*,representation="relational",limit=16):
        if type(representation) is not str or representation not in ("exact","spatial","relational") or type(limit) is not int or not 1<=limit<=MAX_QUERY_RESULTS:
            raise ValueError("Invalid visual memory query")
        scope,episodes,_,_=self.snapshot()
        observation=describe(png)
        index=("exact","spatial","relational").index(representation)
        state=observation[representation]
        groups=defaultdict(list)
        for ep in episodes:
            for before,key,after,reward,terminal in ep["transitions"]:
                if before[index]==state:
                    groups[key].append((ep["session"],before[0],after[index],reward,terminal))
        candidates=[]
        for key,rows in groups.items():
            outcomes=Counter((after,reward,terminal) for _,_,after,reward,terminal in rows)
            total=len(rows)
            # Distinct exact inputs collapsing into one descriptor expose
            # possible aliasing, not semantic equivalence.
            candidates.append(dict(action=key,observations=total,
                episodes=len({s for s,*_ in rows}),exact_inputs=len({b for _,b,*_ in rows}),
                mean_observed_reward=sum(r for _,_,_,r,_ in rows)/total,
                distinct_outcomes=len(outcomes),modal_fraction=max(outcomes.values())/total,
                omitted_outcomes=max(0,len(outcomes)-MAX_QUERY_OUTCOMES),
                outcomes=[dict(next_state=a,reward=r,terminal=t,count=n)
                          for (a,r,t),n in sorted(outcomes.items(),key=lambda item:(-item[1],item[0]))[:MAX_QUERY_OUTCOMES]]))
        candidates.sort(key=lambda c:(-c["episodes"],-c["observations"],c["action"]))
        return dict(scope=scope,representation=representation,observation=observation,
                    candidates=candidates[:limit],total_candidates=len(candidates),
                    authority="descriptive-only",native_authority=False,
                    action_authority=False,promotion=False)


def query_file(root,path,*,representation="relational",limit=16):
    return VisualMemory(root).query(_read(Path(path),MAX_FRAME_BYTES),
                                    representation=representation,limit=limit)
