"""Persistent evidence and immutable session recordings."""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path
from contextlib import closing

from .core import Observation, Skill


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class Profile:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS evidence (
                    session TEXT NOT NULL, step INTEGER NOT NULL, before_hash TEXT NOT NULL,
                    after_hash TEXT NOT NULL, key TEXT NOT NULL, hypothesis TEXT NOT NULL,
                    reward REAL, skill TEXT, PRIMARY KEY(session, step));
                CREATE TABLE IF NOT EXISTS versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL NOT NULL, skills TEXT NOT NULL,
                    score REAL NOT NULL, baseline REAL NOT NULL);
            """)

    def connect(self):
        return sqlite3.connect(self.root / "knowledge.sqlite3", timeout=10)

    def record(self, session, step, before, after, key, hypothesis, reward, skill):
        with closing(self.connect()) as db, db:
            db.execute("INSERT INTO evidence VALUES (?,?,?,?,?,?,?,?)", (session, step, before, after, key, hypothesis, reward, canonical(skill.to_dict()) if skill else None))

    def history(self, limit=20):
        with closing(self.connect()) as db:
            rows = db.execute("SELECT before_hash,key,hypothesis,reward,after_hash FROM evidence ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
        return [dict(zip(("before", "key", "hypothesis", "reward", "after"), row)) for row in reversed(rows)]

    def candidates(self) -> list[Skill]:
        # Evidence of positive/negative outcomes; unknown outcomes never qualify.
        with closing(self.connect()) as db:
            rows = db.execute("""SELECT skill FROM evidence WHERE skill IS NOT NULL GROUP BY skill
                HAVING SUM(CASE WHEN reward > 0 THEN 1 ELSE 0 END) >= 1
                AND SUM(CASE WHEN reward <= 0 THEN 1 ELSE 0 END) = 0 ORDER BY skill LIMIT 100""").fetchall()
        return [Skill.parse(json.loads(row[0])) for row in rows]

    def champion(self) -> tuple[int | None, list[Skill]]:
        with closing(self.connect()) as db:
            row = db.execute("SELECT id,skills FROM versions ORDER BY id DESC LIMIT 1").fetchone()
        return (None, []) if row is None else (row[0], [Skill.parse(s) for s in json.loads(row[1])])

    def promote(self, skills: list[Skill], score: float, baseline: float) -> int:
        if score <= baseline or not skills:
            raise ValueError("Candidate must improve benchmark")
        with closing(self.connect()) as db, db:
            cursor = db.execute("INSERT INTO versions(created,skills,score,baseline) VALUES (?,?,?,?)", (time.time(), canonical([s.to_dict() for s in skills]), score, baseline))
            return cursor.lastrowid


class Recording:
    def __init__(self, root: Path, max_bytes: int = 64 * 1024 * 1024):
        self.id = uuid.uuid4().hex
        self.path = root / "sessions" / self.id
        self.path.mkdir(parents=True)
        self.max_bytes = max_bytes
        self.used = 0
        self.started = time.monotonic()
        self.event("session_start", utc=time.time())

    def _charge(self, n: int):
        if self.used + n > self.max_bytes:
            raise RuntimeError("Session recording quota exceeded")
        self.used += n

    def event(self, kind: str, **fields):
        data = (canonical({"event": kind, "elapsed": time.monotonic() - self.started, **fields}) + "\n").encode()
        self._charge(len(data))
        with (self.path / "events.jsonl").open("ab") as fp:
            fp.write(data)

    def frame(self, obs: Observation) -> str:
        name = obs.digest + ".png"
        path = self.path / name
        if not path.exists():
            self._charge(len(obs.png))
            path.write_bytes(obs.png)
        return name
