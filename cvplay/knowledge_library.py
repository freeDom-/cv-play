"""Explicitly exported declarative skills, never a global champion or reward store."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import json
import re
import sqlite3
from io import BytesIO
from PIL import Image

from .actions import capabilities_for
from .core import Skill,Observation,MAX_FRAME_BYTES,matching_skills
from .replay import _caps
from .storage import canonical

MAX_ENTRIES=256
MAX_ENTRY_BYTES=16384
MAX_TOTAL_BYTES=2*1024*1024
DIGEST=re.compile(r"[a-f0-9]{64}")


def environments():
    from .demo import DemoGame
    from .puzzle import GatePuzzle
    from .targets import TargetPuzzle
    from .markers import MarkerPuzzle
    from .anchor_game import AnchorPuzzle
    from .moving import MovingPuzzle
    from .tictactoe import TicTacToe
    from .benchmark_games import TimingPlatformer,ResourceWorkshop
    return {"stages":DemoGame,"gates":GatePuzzle,"targets":TargetPuzzle,
            "platformer":TimingPlatformer,"workshop":ResourceWorkshop,
            "markers":MarkerPuzzle,"anchors":AnchorPuzzle,"moving":MovingPuzzle,"tictactoe":TicTacToe}


def _scope(game):
    games=environments()
    if not isinstance(game,str) or game not in games:
        raise ValueError("Knowledge export requires a registered offline source game")
    return capabilities_for(games[game])


def _entry(raw):
    if (not isinstance(raw,dict) or set(raw)!={"schema_version","game","capabilities","source_version","source_snapshot","skill","authority"}
            or type(raw["schema_version"]) is not int or raw["schema_version"]!=1 or raw["authority"]!="candidate-only"
            or type(raw["source_version"]) is not int or raw["source_version"]<1 or
            not isinstance(raw["source_snapshot"],str) or not DIGEST.fullmatch(raw["source_snapshot"])):
        raise ValueError("Invalid knowledge entry")
    caps=_scope(raw["game"])
    if _caps(raw["capabilities"])!=caps:
        raise ValueError("Knowledge source capabilities differ")
    skill=Skill.parse(raw["skill"])
    caps.authorize(skill.action)
    if canonical(skill.to_dict())!=canonical(raw["skill"]):
        raise ValueError("Noncanonical knowledge skill")
    return skill


class KnowledgeLibrary:
    def __init__(self,root):
        self.root=Path(root)
        self.path=self.root/"library.sqlite3"
        if self.root.is_symlink() or self.path.is_symlink():
            raise ValueError("Knowledge library requires local files")

    def connect(self,write=False):
        if self.root.is_symlink() or self.path.is_symlink():
            raise ValueError("Invalid knowledge library path")
        if any((p/"knowledge.sqlite3").exists() for p in (self.root,*self.root.resolve().parents)):
            raise ValueError("Knowledge library must not be inside a game profile")
        if write:
            self.root.mkdir(parents=True,exist_ok=True)
            return sqlite3.connect(self.path,timeout=10)
        if not self.path.is_file():
            raise ValueError("Knowledge library does not exist")
        db=sqlite3.connect(self.path.resolve().as_uri()+"?mode=ro",uri=True,timeout=10)
        db.execute("PRAGMA query_only=ON")
        return db

    def add(self,entries):
        if not isinstance(entries,list) or not 1<=len(entries)<=100:
            raise ValueError("Invalid knowledge export size")
        rows={}
        for entry in entries:
            _entry(entry)
            raw=canonical(entry)
            if len(raw.encode())>MAX_ENTRY_BYTES:
                raise ValueError("Knowledge entry exceeds byte budget")
            rows[sha256(raw.encode()).hexdigest()]=raw
        with closing(self.connect(True)) as db,db:
            db.execute("CREATE TABLE IF NOT EXISTS entries (id TEXT PRIMARY KEY,data TEXT NOT NULL)")
            db.execute("BEGIN IMMEDIATE")
            count,size=db.execute("SELECT COUNT(*),COALESCE(SUM(length(CAST(data AS BLOB))),0) FROM entries").fetchone()
            for ident,raw in rows.items():
                existing=db.execute("SELECT CASE WHEN length(CAST(data AS BLOB))<=? THEN data END FROM entries WHERE id=?",(MAX_ENTRY_BYTES,ident)).fetchone()
                if existing:
                    if existing[0]!=raw:
                        raise ValueError("Knowledge entry corruption")
                    continue
                count+=1
                size+=len(raw.encode())
                if count>MAX_ENTRIES or size>MAX_TOTAL_BYTES:
                    raise ValueError("Knowledge library capacity exceeded")
                db.execute("INSERT INTO entries VALUES (?,?)",(ident,raw))
        return sorted(rows)

    def entries(self,*,game=None):
        if game is not None:
            _scope(game)
        with closing(self.connect()) as db:
            rows=db.execute("SELECT id,CASE WHEN length(CAST(data AS BLOB))<=? THEN data END FROM entries ORDER BY id LIMIT ?",(MAX_ENTRY_BYTES,MAX_ENTRIES+1)).fetchall()
        if len(rows)>MAX_ENTRIES:
            raise ValueError("Knowledge library entry budget exceeded")
        result=[]
        size=0
        for ident,raw in rows:
            if not isinstance(raw,str) or sha256(raw.encode()).hexdigest()!=ident:
                raise ValueError("Knowledge entry checksum differs")
            size+=len(raw.encode())
            if size>MAX_TOTAL_BYTES:
                raise ValueError("Knowledge library byte budget exceeded")
            entry=json.loads(raw)
            _entry(entry)
            if canonical(entry)!=raw:
                raise ValueError("Noncanonical knowledge entry")
            if game is None or entry["game"]==game:
                result.append(dict(id=ident,**entry))
        return result

    def search(self,obs,target_game,*,limit=16):
        if type(limit) is not int or not 1<=limit<=32 or not isinstance(obs,Observation):
            raise ValueError("Invalid knowledge search")
        if not isinstance(obs.png,bytes) or not 1<=len(obs.png)<=MAX_FRAME_BYTES:
            raise ValueError("Invalid knowledge screenshot size")
        with Image.open(BytesIO(obs.png)) as im:
            if im.format!="PNG" or im.mode!="RGB" or not 1<=im.width<=1280 or not 1<=im.height<=960:
                raise ValueError("Invalid knowledge screenshot format")
            im.load()
        caps=_scope(target_game)
        candidates=[]
        for entry in self.entries():
            if entry["game"]==target_game:
                continue
            skill=Skill.parse(entry["skill"])
            try:
                caps.authorize(skill.action)
            except ValueError:
                continue
            candidates.append((entry,skill))
        matched=matching_skills(obs,[skill for _,skill in candidates])
        return [entry for entry,skill in candidates if skill in matched][:limit]


def export_champion(source,library,game,version):
    """Read an exact local champion snapshot; no evidence or secrets are exported."""
    if type(version) is not int or version<1:
        raise ValueError("Specify an exact source version")
    caps=_scope(game)
    source=Path(source)
    lib=KnowledgeLibrary(library)
    if source.resolve()==lib.root.resolve() or source.resolve() in lib.root.resolve().parents:
        raise ValueError("Library must be separate from source profile")
    path=source/"knowledge.sqlite3"
    if source.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("Source profile must exist")
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=10)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        if db.execute("SELECT value FROM metadata WHERE key='environment'").fetchone()!=(game,):
            raise ValueError("Source environment differs")
        row=db.execute("SELECT CASE WHEN length(CAST(skills AS BLOB))<=? THEN skills END FROM versions WHERE id=?",(MAX_TOTAL_BYTES,version)).fetchone()
    if not row or not isinstance(row[0],str):
        raise ValueError("Unknown or oversized source snapshot")
    skills=json.loads(row[0])
    if not isinstance(skills,list) or not 1<=len(skills)<=100:
        raise ValueError("Invalid source snapshot")
    snapshot=sha256(canonical(skills).encode()).hexdigest()
    entries=[dict(schema_version=1,game=game,capabilities=caps.describe(),source_version=version,
                  source_snapshot=snapshot,skill=Skill.parse(raw).to_dict(),authority="candidate-only") for raw in skills]
    ids=lib.add(entries)
    return dict(game=game,source_version=version,source_snapshot=snapshot,entries=ids,
                authority="candidate-only",promotion=False)
