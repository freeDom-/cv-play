"""Profile-local discovery checkpoints. State is not execution authority."""
from contextlib import closing, contextmanager
import json
import re
import uuid

from .storage import canonical

_MODES = frozenset({"train", "evaluate", "play"})
_TERMINAL = frozenset({"completed", "cancelled", "failed"})
_ID = re.compile(r"[a-f0-9]{32}")
_SCOPE = re.compile(r"[a-f0-9]{64}")
_LIMITS = {"actions": 100_000, "model_calls": 10_000, "wall_ms": 24 * 60 * 60 * 1000, "retries": 10_000}
_COUNTS = ("screens_discovered", "screens_verified", "screens_unknown",
           "controls_discovered", "controls_verified", "controls_unknown")
_MAX_JOBS = 256
_MAX_REFERENCES = 128
_MAX_JSON_BYTES = 16_384


class CheckpointConflict(RuntimeError):
    """The checkpoint changed; refresh without replaying the old operation."""


def _identifier(value, pattern, message):
    if type(value) is not str or pattern.fullmatch(value) is None:
        raise ValueError(message)
    return value


def _numbers(values, limits, *, partial=False):
    if (type(values) is not dict or not values.keys() <= limits.keys() or
            (not partial and values.keys() != limits.keys()) or
            any(type(n) is not int or not 0 <= n <= limits[k] for k, n in values.items())):
        raise ValueError("Invalid discovery counters")
    return dict(values)


def _counts(values):
    values = _numbers(values, dict.fromkeys(_COUNTS, 1_000_000))
    if any(values[k + "_verified"] > values[k + "_discovered"] for k in ("screens", "controls")):
        raise ValueError("Verified count exceeds discovered count")
    return values


def _references(values):
    if type(values) not in (tuple, list) or len(values) > _MAX_REFERENCES:
        raise ValueError("Invalid discovery evidence references")
    refs = [_identifier(value, _ID, "Invalid discovery evidence reference") for value in values]
    if len(set(refs)) != len(refs):
        raise ValueError("Duplicate discovery evidence reference")
    return refs


def _new_mode(mode):
    if type(mode) is not str or mode not in _MODES:
        raise ValueError("Invalid discovery mode")
    return mode


class DiscoveryCheckpoints:
    """Bounded, versioned snapshots in the existing profile database.

    Each write uses a caller-supplied revision, so two workers cannot silently
    overwrite one another. Loading a checkpoint never claims or starts a job.
    """

    def __init__(self, profile):
        self._profile = profile

    @contextmanager
    def _write(self):
        with closing(self._profile.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS discovery_checkpoints_v1
                (job TEXT PRIMARY KEY, revision INTEGER NOT NULL, payload TEXT NOT NULL)
                WITHOUT ROWID""")
            yield db

    @staticmethod
    def _render(job, revision, state):
        return dict(state, schema_version=1, job=job, revision=revision,
                    requires_fresh_authorization=True)

    @staticmethod
    def _exists(db):
        return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND "
                          "name='discovery_checkpoints_v1'").fetchone() is not None

    @classmethod
    def _load(cls, db, job):
        _identifier(job, _ID, "Invalid discovery job identifier")
        row = db.execute("""SELECT revision,
            CASE WHEN length(CAST(payload AS BLOB)) <= ? THEN payload END
            FROM discovery_checkpoints_v1 WHERE job=?""", (_MAX_JSON_BYTES, job)).fetchone() if cls._exists(db) else None
        if row is None:
            raise KeyError("Unknown discovery checkpoint")
        return row[0], cls._decode(*row)

    @staticmethod
    def _decode(revision, raw):
        if type(revision) is not int or revision < 0 or type(raw) is not str:
            raise ValueError("Invalid persisted discovery checkpoint")
        state = json.loads(raw)
        fields = {"mode", "scope", "status", "limits", "used", "progress", "evidence"}
        if type(state) is not dict or state.keys() != fields:
            raise ValueError("Invalid persisted discovery checkpoint")
        mode = _new_mode(state["mode"])
        _identifier(state["scope"], _SCOPE, "Invalid discovery scope")
        status = state["status"]
        if type(status) is not str or status not in _TERMINAL | {"open", "paused"}:
            raise ValueError("Invalid discovery status")
        limits = _numbers(state["limits"], _LIMITS)
        if mode == "play" and limits["model_calls"]:
            raise ValueError("Play checkpoint must be model-free")
        _numbers(state["used"], limits)
        _counts(state["progress"])
        _references(state["evidence"])
        return state

    @classmethod
    def summaries(cls, db):
        """Bounded selection metadata without exposing recordings or scope."""
        if not cls._exists(db):
            return dict(checkpoints=[], invalid=0)
        rows = db.execute("""SELECT job, revision,
            CASE WHEN length(CAST(payload AS BLOB)) <= ? THEN payload END
            FROM discovery_checkpoints_v1 ORDER BY job LIMIT ?""",
            (_MAX_JSON_BYTES, _MAX_JOBS + 1)).fetchall()
        if len(rows) > _MAX_JOBS:
            raise ValueError("Invalid persisted discovery checkpoint capacity")
        checkpoints, invalid = [], 0
        for job, revision, raw in rows:
            try:
                _identifier(job, _ID, "Invalid discovery job identifier")
                state = cls._decode(revision, raw)
            except (ValueError, RecursionError):
                invalid += 1
                continue
            checkpoints.append(dict(job=job, mode=state["mode"], status=state["status"],
                                    used=state["used"], limits=state["limits"],
                                    recordings=len(state["evidence"])))
        return dict(checkpoints=checkpoints, invalid=invalid)

    def create(self, mode, scope, limits):
        mode = _new_mode(mode)
        scope = _identifier(scope, _SCOPE, "Invalid discovery scope")
        limits = _numbers(limits, _LIMITS)
        if mode == "play" and limits["model_calls"]:
            raise ValueError("Play checkpoint must be model-free")
        state = dict(mode=mode, scope=scope, status="open", limits=limits,
                     used=dict.fromkeys(limits, 0), progress=dict.fromkeys(_COUNTS, 0), evidence=[])
        job = uuid.uuid4().hex
        with self._write() as db:
            if db.execute("SELECT COUNT(*) FROM discovery_checkpoints_v1").fetchone()[0] >= _MAX_JOBS:
                raise ValueError("Discovery checkpoint capacity reached")
            db.execute("INSERT INTO discovery_checkpoints_v1 VALUES (?,?,?)", (job, 0, canonical(state)))
        return self._render(job, 0, state)

    @classmethod
    def read(cls, db, job):
        """Read a validated snapshot using an existing read-only connection."""
        revision, state = cls._load(db, job)
        return cls._render(job, revision, state)

    def get(self, job):
        with closing(self._profile.connect()) as db:
            return self.read(db, job)

    def resume_snapshot(self, job, *, mode, scope):
        """Return resume data only. The caller must separately obtain authority."""
        mode = _new_mode(mode)
        scope = _identifier(scope, _SCOPE, "Invalid discovery scope")
        info = self.get(job)
        if (info["mode"], info["scope"]) != (mode, scope):
            raise ValueError("Discovery checkpoint mode or scope changed")
        if info["status"] in _TERMINAL:
            raise ValueError("Discovery checkpoint is terminal")
        return info

    def _change(self, job, expected_revision, change):
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("Invalid discovery checkpoint revision")
        with self._write() as db:
            revision, state = self._load(db, job)
            if revision != expected_revision:
                raise CheckpointConflict("Discovery checkpoint changed")
            if state["status"] in _TERMINAL:
                raise ValueError("Discovery checkpoint is terminal")
            change(state)
            payload = canonical(state)
            if len(payload.encode()) > _MAX_JSON_BYTES:
                raise ValueError("Discovery checkpoint exceeds size limit")
            db.execute("UPDATE discovery_checkpoints_v1 SET revision=?,payload=? WHERE job=?",
                       (revision + 1, payload, job))
        return self._render(job, revision + 1, state)

    def reserve(self, job, expected_revision, amounts):
        """Charge a slice before work, with no refunds on failure or restart.

        Reservation is accounting only. Wall time is a reserved millisecond
        allowance; the operator must enforce deadlines separately.
        """
        amounts = _numbers(amounts, _LIMITS, partial=True)
        if not any(amounts.values()):
            raise ValueError("Empty discovery reservation")

        def charge(state):
            used = {k: v + amounts.get(k, 0) for k, v in state["used"].items()}
            _numbers(used, state["limits"])
            state.update(used=used, status="open")

        return self._change(job, expected_revision, charge)

    def checkpoint(self, job, expected_revision, *, progress, evidence=(), pause=False, terminal=None):
        """Apply progress/evidence and optionally settle the job in one write."""
        progress = _counts(progress)
        evidence = _references(evidence)
        if type(pause) is not bool:
            raise ValueError("Invalid discovery pause flag")
        if terminal is not None and (pause or type(terminal) is not str or terminal not in _TERMINAL):
            raise ValueError("Invalid terminal discovery status")

        def save(state):
            if any(progress[k] < state["progress"][k] for k in _COUNTS if not k.endswith("_unknown")):
                raise ValueError("Discovery cumulative progress moved backwards")
            refs = _references(list(dict.fromkeys([*state["evidence"], *evidence])))
            state.update(progress=progress, evidence=refs)
            if terminal is not None:
                state["status"] = terminal
            elif pause:
                state["status"] = "paused"

        return self._change(job, expected_revision, save)

    def finish(self, job, expected_revision, status):
        if type(status) is not str or status not in _TERMINAL:
            raise ValueError("Invalid terminal discovery status")
        return self._change(job, expected_revision, lambda state: state.update(status=status))
