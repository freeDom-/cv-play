"""Persistent evidence and immutable session recordings."""
from __future__ import annotations

import errno
import json
import os
import tempfile
import math
import sqlite3
import time
import uuid
from pathlib import Path
from contextlib import closing

from .core import Action, Observation, Skill
from .actions import ExtendedAction, action_dict


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


_UNSET = object()


class Profile:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS evidence (
                    session TEXT NOT NULL, step INTEGER NOT NULL, before_hash TEXT NOT NULL,
                    after_hash TEXT NOT NULL, key TEXT NOT NULL, hypothesis TEXT NOT NULL,
                    reward REAL, skill TEXT, PRIMARY KEY(session, step));
                CREATE TABLE IF NOT EXISTS versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL NOT NULL, skills TEXT NOT NULL,
                    score REAL NOT NULL, baseline REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS version_events (
                    version INTEGER PRIMARY KEY REFERENCES versions(id), details TEXT NOT NULL);
            """)
            db.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in db.execute("PRAGMA table_info(evidence)")}
            if "reward_source" not in columns:
                db.execute("ALTER TABLE evidence ADD COLUMN reward_source TEXT NOT NULL DEFAULT 'native'")

    def connect(self):
        return sqlite3.connect(self.root / "knowledge.sqlite3", timeout=10)

    def check_environment(self, environment, *, db=None):
        """Check compatibility without assigning an unused profile.

        Pass the caller's connection to check in the same transaction as the
        evidence read or write, rather than in a separate snapshot.
        """
        if db is None:
            with closing(self.connect()) as connection:
                return self.check_environment(environment, db=connection)
        row = db.execute("SELECT value FROM metadata WHERE key='environment'").fetchone()
        if row and row[0] != environment:
            raise ValueError("Profile belongs to a different environment")

    def bind_environment(self, environment):
        """Prevent mixing knowledge across explicitly selected environments."""
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self.check_environment(environment, db=db)
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('environment',?)", (environment,))

    def setting(self, key):
        with closing(self.connect()) as db:
            row = db.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set_setting(self, key, value):
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO metadata VALUES (?,?)", (key, canonical(value)))

    def evaluation_seeds(self, default, requested=None):
        def validate(values):
            if (not isinstance(values, (tuple,list)) or not 1 <= len(values) <= 64 or
                    any(type(v) is not int or not 0 <= v <= 10**9 for v in values) or
                    len(set(values)) != len(values)):
                raise ValueError("Expected 1–64 unique nonnegative evaluation seeds")
            return tuple(values)
        default = validate(default)
        requested = validate(requested) if requested is not None else None
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT value FROM metadata WHERE key='evaluation_seeds'").fetchone()
            if row:
                current = validate(json.loads(row[0]))
                if requested is not None and requested != current:
                    raise ValueError("Evaluation seeds are pinned; use a new profile for a new benchmark")
                return current
            current = requested if requested is not None else default
            # Existing profiles have unknown historical training/experiment seed usage.
            if requested is not None and requested != default and (
                    db.execute("SELECT 1 FROM evidence LIMIT 1").fetchone() or
                    db.execute("SELECT 1 FROM versions LIMIT 1").fetchone() or
                    (self.root / "experiments.sqlite3").exists()):
                raise ValueError("Custom evaluation seeds require a fresh profile")
            db.execute("INSERT INTO metadata VALUES ('evaluation_seeds',?)", (canonical(current),))
            return current

    def reserve_training_seeds(self, count, excluded, *, explicit=None):
        if type(count) is not int or not 1 <= count <= 100:
            raise ValueError("Invalid training seed count")
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT value FROM metadata WHERE key='training_seed_cursor'").fetchone()
            # Legacy CLI runs reused small seeds; begin in a separate range for
            # pre-upgrade profiles with historical evidence or champion versions.
            cursor = int(row[0]) if row else (
                1_000_000 if (db.execute("SELECT 1 FROM evidence LIMIT 1").fetchone() or
                              db.execute("SELECT 1 FROM versions LIMIT 1").fetchone()) else 0)
            if explicit is not None:
                if type(explicit) is not int or not 0 <= explicit <= 10**9-count:
                    raise ValueError("Invalid training seed")
                start = explicit
                if any(start <= seed < start+count for seed in excluded):
                    raise ValueError("Training seeds overlap evaluation seeds")
            else:
                start = cursor
                while any(start <= seed < start+count for seed in excluded):
                    start = max(seed for seed in excluded if start <= seed < start+count)+1
            if start+count > 10**9:
                raise ValueError("Training seed space exhausted")
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('training_seed_cursor',?)",
                       (str(max(cursor,start+count)),))
            return start

    def versions(self):
        with closing(self.connect()) as db:
            rows = db.execute("""SELECT v.id,v.score,v.baseline,e.details FROM versions v
                LEFT JOIN version_events e ON v.id=e.version ORDER BY v.id DESC""").fetchall()
        return [dict(id=i, score=score, baseline=baseline, details=json.loads(d) if d else None)
                for i,score,baseline,d in rows]

    def rollback(self, version, *, expected_version):
        """Append a restored immutable version, retaining all prior records."""
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT MAX(id) FROM versions").fetchone()[0]
            if current != expected_version:
                raise RuntimeError("Champion changed; retry rollback")
            row = db.execute("SELECT skills,score,baseline FROM versions WHERE id=?", (version,)).fetchone()
            if row is None or version == current:
                raise ValueError("Expected an existing historical version")
            cursor = db.execute("INSERT INTO versions(created,skills,score,baseline) VALUES (?,?,?,?)",
                                (time.time(), *row))
            db.execute("INSERT INTO version_events VALUES (?,?)",
                       (cursor.lastrowid, canonical(dict(reason="rollback", restored=version, previous=current))))
            return cursor.lastrowid

    def record(self, session, step, before, after, key, hypothesis, reward, skill, *, reward_source="native", exploration=None):
        if reward_source not in ("native", "visual_proxy"):
            raise ValueError("Invalid reward source")
        with closing(self.connect()) as db, db:
            db.execute("INSERT INTO evidence VALUES (?,?,?,?,?,?,?,?,?)", (session, step, before, after, key, hypothesis, reward, canonical(skill.to_dict()) if skill else None, reward_source))
            if exploration is not None:
                exploration.write(db)

    def history(self, limit=20):
        with closing(self.connect()) as db:
            rows = db.execute("SELECT before_hash,key,hypothesis,reward,after_hash,reward_source FROM evidence ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
        history = []
        for row in reversed(rows):
            entry = dict(zip(("before", "key", "hypothesis", "reward", "after", "reward_source"), row))
            # The existing key column is the durable action identity; keep it for
            # old clients and reconstruct the structured action without a migration.
            key = entry["key"]
            try:
                action = (ExtendedAction.parse(json.loads(key[len("action-v2:"):]))
                          if key.startswith("action-v2:") else Action(key))
            except (TypeError, ValueError):
                # Older or externally imported evidence can contain opaque keys.
                # Preserve the evidence rather than inventing an action.
                pass
            else:
                entry["action"] = action_dict(action)
            history.append(entry)
        return history

    def hypotheses(self, limit=100):
        """Outcome counts for hypotheses, not calibrated truth probabilities."""
        with closing(self.connect()) as db:
            rows = db.execute("""SELECT hypothesis,key,reward_source,COUNT(*),
                SUM(CASE WHEN reward > 0 THEN 1 ELSE 0 END),
                SUM(CASE WHEN reward <= 0 THEN 1 ELSE 0 END),
                SUM(CASE WHEN reward IS NULL THEN 1 ELSE 0 END)
                FROM evidence WHERE hypothesis != '' GROUP BY hypothesis,key,reward_source
                ORDER BY MAX(rowid) DESC LIMIT ?""", (limit,)).fetchall()
        return [dict(hypothesis=h, key=k, reward_source=source, observations=n, positive=p, nonpositive=f, unknown=u,
                     status="mixed" if p and f else "positive_outcomes" if p else
                     "nonpositive_outcomes" if f else "unverified") for h,k,source,n,p,f,u in rows]

    def candidates(self) -> list[Skill]:
        # Evidence of positive/negative outcomes; unknown outcomes never qualify.
        with closing(self.connect()) as db:
            rows = db.execute("""SELECT skill FROM evidence WHERE skill IS NOT NULL AND reward_source = 'native' GROUP BY skill
                HAVING SUM(CASE WHEN reward > 0 THEN 1 ELSE 0 END) >= 1
                AND SUM(CASE WHEN reward <= 0 THEN 1 ELSE 0 END) = 0 ORDER BY skill LIMIT 100""").fetchall()
        return [Skill.parse(json.loads(row[0])) for row in rows]

    def champion(self) -> tuple[int | None, list[Skill]]:
        with closing(self.connect()) as db:
            row = db.execute("SELECT id,skills FROM versions ORDER BY id DESC LIMIT 1").fetchone()
        return (None, []) if row is None else (row[0], [Skill.parse(s) for s in json.loads(row[1])])

    def promote(self, skills: list[Skill], score: float, baseline: float, *, expected_version=_UNSET,
                efficiency=None, benchmark=None) -> int:
        # Ties are allowed only through an explicit, strict efficiency improvement.
        tie = (isinstance(efficiency, (tuple,list)) and len(efficiency) == 4 and
               all(type(n) is int and n >= 0 for n in efficiency) and
               efficiency[1] <= efficiency[0] and efficiency[3] <= efficiency[2] and
               (efficiency[1] < efficiency[0] or efficiency[3] < efficiency[2]))
        if (not math.isfinite(score) or not math.isfinite(baseline) or score < baseline or
                (score == baseline and not tie) or not skills):
            raise ValueError("Candidate must improve benchmark")
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT MAX(id) FROM versions").fetchone()[0]
            if expected_version is not _UNSET and current != expected_version:
                raise RuntimeError("Champion changed during evaluation; retry training")
            if score == baseline:
                if current is None or expected_version is _UNSET:
                    raise ValueError("Efficiency promotion requires a pinned champion")
                previous = db.execute("SELECT skills FROM versions WHERE id=?", (current,)).fetchone()
                if len(json.loads(previous[0])) != efficiency[2] or len(skills) != efficiency[3]:
                    raise ValueError("Efficiency metrics disagree with skill counts")
            cursor = db.execute("INSERT INTO versions(created,skills,score,baseline) VALUES (?,?,?,?)", (time.time(), canonical([s.to_dict() for s in skills]), score, baseline))
            db.execute("INSERT INTO version_events VALUES (?,?)", (cursor.lastrowid,
                       canonical(dict(reason="efficiency" if score == baseline else "reward",
                                      efficiency=efficiency, benchmark=benchmark, previous=current))))
            return cursor.lastrowid


DEFAULT_RECORDING_BYTES = 64 * 1024 * 1024


def storage_full(exc):
    return ((isinstance(exc, OSError) and
             (exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", -1)) or
              getattr(exc, "winerror", None) in (39, 112))) or
            (isinstance(exc, sqlite3.Error) and
             getattr(exc, "sqlite_errorcode", 0) & 255 == sqlite3.SQLITE_FULL))


class RecordingWriteError(RuntimeError):
    """Sanitized, latched recording I/O failure; never retry the trajectory."""
    def __init__(self, session, operation, cause):
        super().__init__("Session recording write failed")
        self.session = session
        self.operation = operation
        self.disk_full = storage_full(cause)


class Recording:
    def __init__(self, root: Path, max_bytes: int = DEFAULT_RECORDING_BYTES, *, terminal_reserve=0):
        if type(terminal_reserve) is not int or not 0<=terminal_reserve<max_bytes:
            raise ValueError("Invalid terminal recording reserve")
        self.terminal_reserve=terminal_reserve
        self.id = uuid.uuid4().hex
        self.path = root / "sessions" / self.id
        self.max_bytes = max_bytes
        self.used = 0
        self.started = time.monotonic()
        self._write_failure = None
        try:
            self.path.mkdir(parents=True)
        except OSError as exc:
            self._fail("directory", exc)
        self.event("session_start", utc=time.time())

    def _fail(self, operation, exc):
        self._write_failure = RecordingWriteError(self.id, operation, exc)
        raise self._write_failure from exc

    def _ensure_writable(self):
        if self._write_failure is not None:
            # Do not append a misleading terminal record to a damaged log.
            raise RecordingWriteError(self.id, self._write_failure.operation,
                                      self._write_failure.__cause__) from self._write_failure

    def _charge(self, n: int, *, terminal=False):
        limit=self.max_bytes if terminal else self.max_bytes-self.terminal_reserve
        if self.used + n > limit:
            raise RuntimeError("Session recording quota exceeded")
        self.used += n

    @staticmethod
    def _write_all(handle, data):
        if handle.write(data) != len(data):
            raise OSError(errno.EIO, "Short recording write")

    def event(self, kind: str, **fields):
        self._ensure_writable()
        data = (canonical({"event": kind, "elapsed": time.monotonic() - self.started, **fields}) + "\n").encode()
        self._charge(len(data),terminal=kind in ("session_end","session_error"))
        path = self.path / "events.jsonl"
        offset = None
        try:
            with path.open("ab", buffering=0) as fp:
                offset = fp.tell()
                self._write_all(fp, data)
        except OSError as exc:
            # Best-effort removal of only the failed append. Never remove prior
            # events; even if truncation fails the recording is latched failed.
            if offset is not None:
                try:
                    with path.open("r+b", buffering=0) as fp:
                        fp.truncate(offset)
                except OSError:
                    pass
            self._fail("event", exc)

    def frame(self, obs: Observation) -> str:
        self._ensure_writable()
        name = obs.digest + ".png"
        path = self.path / name
        temp = None
        try:
            if not path.exists():
                self._charge(len(obs.png))
                # Publish only a fully written frame; a failed write cannot
                # leave a partial digest-named PNG eligible for reuse.
                with tempfile.NamedTemporaryFile(mode="wb", buffering=0, dir=self.path,
                        prefix=".frame-", suffix=".tmp", delete=False) as fp:
                    temp = Path(fp.name)
                    self._write_all(fp, obs.png)
                os.replace(temp, path)
                temp = None
        except OSError as exc:
            self._fail("frame", exc)
        finally:
            if temp is not None:
                try:
                    temp.unlink()
                except OSError:
                    pass
        return name
