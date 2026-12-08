"""Immutable, bounded credit-policy checkpoints with explicit selection history.

Selection does not rewrite training evidence, change the training revision, or
promote a champion. A checkpoint restores a frozen policy, not a mid-episode RNG.
"""
from contextlib import closing
from hashlib import sha256
import json
import math
import sqlite3

from .credit import CreditStore, MAX_EPISODES, MAX_VALUES, DIGEST, GAMMA, _settings
from .storage import canonical

MAX_CHECKPOINTS = 32
MAX_PAYLOAD = 16 * 1024 * 1024
MAX_TOTAL = 64 * 1024 * 1024
MAX_SELECTIONS = 256


class CheckpointStore:
    def __init__(self, profile, game):
        self.profile = profile
        self.game = game
        _, _, caps, provider = _settings(game, 1)
        self.credit = CreditStore(profile, game, caps, create=False, provider=provider)
        self.scope = dict(schema_version=1, algorithm="credit-v1",
                          credit_scope=json.loads(self.credit.scope),
                          configuration=dict(gamma=GAMMA, seed_scheme="episode-revision-v1"))
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS checkpoints (
                    id TEXT PRIMARY KEY, payload TEXT NOT NULL, bytes INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS selections (
                    ordinal INTEGER PRIMARY KEY, checkpoint TEXT NOT NULL REFERENCES checkpoints(id));
            """)

    def connect(self):
        db = sqlite3.connect(self.profile.root / "checkpoints.sqlite3", timeout=10)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def _decode(self, ident, payload):
        if not isinstance(ident,str) or not DIGEST.fullmatch(ident) or not isinstance(payload,str):
            raise ValueError("Invalid checkpoint identity or payload")
        raw = payload.encode("utf-8")
        if len(raw)>MAX_PAYLOAD or sha256(raw).hexdigest()!=ident:
            raise ValueError("Checkpoint checksum or size mismatch")
        data = json.loads(payload)
        if (not isinstance(data,dict) or set(data)!={"scope","revision","values"} or
                data["scope"]!=self.scope or canonical(data)!=payload):
            raise ValueError("Checkpoint scope or schema mismatch")
        revision, rows = data["revision"], data["values"]
        if (type(revision) is not int or not 0<=revision<=MAX_EPISODES or
                not isinstance(rows,list) or len(rows)>MAX_VALUES):
            raise ValueError("Invalid checkpoint state")
        values = {}
        for row in rows:
            if not isinstance(row,list) or len(row)!=4:
                raise ValueError("Invalid checkpoint value")
            state,action,total,count = row
            if (not isinstance(state,str) or not DIGEST.fullmatch(state) or
                    type(total) not in (int,float) or not math.isfinite(total) or
                    type(count) is not int or not 1<=count<=revision):
                raise ValueError("Invalid checkpoint estimate")
            self.credit._authorize(action)
            if (state,action) in values:
                raise ValueError("Duplicate checkpoint estimate")
            values[state,action]=(total,count)
        if list(values) != sorted(values):
            raise ValueError("Noncanonical checkpoint row ordering")
        return revision, values

    def save(self):
        revision, values = self.credit.snapshot()
        payload = canonical(dict(scope=self.scope,revision=revision,
                                 values=[[s,a,t,n] for (s,a),(t,n) in sorted(values.items())]))
        encoded = payload.encode("utf-8")
        ident = sha256(encoded).hexdigest()
        self._decode(ident,payload)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT id FROM checkpoints WHERE id=?", (ident,)).fetchone()
            if existing:
                self._load(db,ident)
                return ident
            count,used = db.execute("SELECT COUNT(*),COALESCE(SUM(length(CAST(payload AS BLOB))),0) FROM checkpoints").fetchone()
            if count>=MAX_CHECKPOINTS or used+len(encoded)>MAX_TOTAL:
                raise ValueError("Checkpoint storage budget exhausted")
            db.execute("INSERT INTO checkpoints VALUES (?,?,?)", (ident,payload,len(encoded)))
        return ident

    def _load(self, db, ident):
        if not isinstance(ident,str) or not DIGEST.fullmatch(ident):
            raise ValueError("Invalid checkpoint identity")
        row = db.execute("SELECT CASE WHEN length(CAST(payload AS BLOB))<=? THEN payload END,bytes FROM checkpoints WHERE id=?",
                         (MAX_PAYLOAD,ident)).fetchone()
        if row is None:
            raise ValueError("Unknown checkpoint")
        payload,size = row
        if not isinstance(payload,str) or len(payload.encode("utf-8"))!=size:
            raise ValueError("Invalid checkpoint payload size")
        return self._decode(ident,payload)

    def load(self, ident):
        with closing(self.connect()) as db:
            return self._load(db,ident)

    def load_selected(self):
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            row = db.execute("SELECT ordinal,checkpoint FROM selections ORDER BY ordinal DESC LIMIT 1").fetchone()
            if row is None or not 1 <= row[0] <= MAX_SELECTIONS:
                raise ValueError("No valid selected checkpoint")
            revision, values = self._load(db,row[1])
            return row[1], revision, values

    def active(self):
        with closing(self.connect()) as db:
            row = db.execute("SELECT ordinal,checkpoint FROM selections ORDER BY ordinal DESC LIMIT 1").fetchone()
            return dict(generation=row[0],checkpoint=row[1]) if row else dict(generation=0,checkpoint=None)

    def select(self, ident, *, expected_generation, confirm=False):
        if confirm is not True or type(expected_generation) is not int or not 0<=expected_generation<=MAX_SELECTIONS:
            raise ValueError("Explicit checkpoint selection confirmation and generation required")
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            generation = db.execute("SELECT COALESCE(MAX(ordinal),0) FROM selections").fetchone()[0]
            if generation!=expected_generation:
                raise RuntimeError("Checkpoint selection changed; retry")
            if generation>=MAX_SELECTIONS:
                raise ValueError("Checkpoint selection budget exhausted")
            self._load(db,ident)
            db.execute("INSERT INTO selections VALUES (?,?)",(generation+1,ident))
            return dict(generation=generation+1,checkpoint=ident)

    def list(self):
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            ids = db.execute("SELECT id FROM checkpoints ORDER BY rowid LIMIT ?",(MAX_CHECKPOINTS+1,)).fetchall()
            if len(ids)>MAX_CHECKPOINTS:
                raise ValueError("Checkpoint count exceeds budget")
            if db.execute("SELECT COALESCE(SUM(length(CAST(payload AS BLOB))),0) FROM checkpoints").fetchone()[0] > MAX_TOTAL:
                raise ValueError("Checkpoint byte budget exceeded")
            result = []
            for (ident,) in ids:
                revision,values = self._load(db,ident)
                result.append(dict(id=ident,revision=revision,state_actions=len(values)))
            row = db.execute("SELECT ordinal,checkpoint FROM selections ORDER BY ordinal DESC LIMIT 1").fetchone()
            return dict(checkpoints=result,active=dict(generation=row[0],checkpoint=row[1]) if row else dict(generation=0,checkpoint=None))
