"""Profile-local mixed-control observations, never input or reward authority."""
from contextlib import closing
from dataclasses import dataclass
import json
import re

from .actions import ActionCapabilities, ExtendedAction, action_dict
from .capture_region import validate_region
from .core import Action
from .native_backend import get_native_backend
from .storage import canonical

_DIGEST = re.compile(r"[a-f0-9]{64}")
_SCOPE_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
MAX_RECORDINGS = 256
MAX_TRIALS = 32
MAX_QUERY_TRIALS = 128
MIN_RECORDINGS = 2


def _digest(value):
    return type(value) is str and _DIGEST.fullmatch(value) is not None


def _schedule(offsets_ms):
    if (type(offsets_ms) is not tuple or not 2 <= len(offsets_ms) <= 8 or
            any(type(n) is not int or not 25 <= n <= 5000 for n in offsets_ms) or
            any(a >= b for a, b in zip(offsets_ms, offsets_ms[1:]))):
        raise ValueError("Invalid settled control sampling schedule")
    return canonical(offsets_ms)


@dataclass(frozen=True)
class ControlContext:
    """Exact pre-action frame and previously assigned (non-ambiguous) history."""
    frame: str
    history: str

    def __post_init__(self):
        if not _digest(self.frame) or not _digest(self.history):
            raise ValueError("Invalid control context")


@dataclass(frozen=True)
class ControlTrial:
    """A trusted caller's settled observations for one action or passive wait."""
    context: ControlContext
    action: Action | ExtendedAction | None
    offsets_ms: tuple[int, ...]
    samples: tuple[str | None, ...]

    def __post_init__(self):
        _schedule(self.offsets_ms)
        if (type(self.context) is not ControlContext or
                type(self.samples) is not tuple or len(self.samples) != len(self.offsets_ms) or
                any(s is not None and not _digest(s) for s in self.samples)):
            raise ValueError("Invalid control observations")


def _control_scope(caps, region, environment, game, capture_size, encoder):
    if (type(caps) is not ActionCapabilities or
            any(type(value) is not str or not _SCOPE_ID.fullmatch(value) for value in (game, encoder))):
        raise ValueError("Invalid mixed-control scope")
    if (type(capture_size) is not tuple or len(capture_size) != 2 or
            any(type(n) is not int or not 1 <= n <= 2_000_000 for n in capture_size)):
        raise ValueError("Expected verified native capture dimensions")
    get_native_backend(environment)
    return canonical(dict(version=1, environment=environment, game=game, encoder=encoder,
                          capabilities=caps.describe(), capture_region=validate_region(region),
                          capture_size=capture_size))


class ContextualControlMemory:
    """Additive, scoped ledger. Existing tap-only observations never migrate into it."""

    def __init__(self, profile, caps, region, *, environment="windows", game, capture_size, encoder):
        self.scope = _control_scope(caps, region, environment, game, capture_size, encoder)
        profile.check_environment(environment)
        self.profile = profile
        self.caps = caps
        self.environment = environment

    def _action(self, action):
        if action is None:
            return "null"
        self.caps.authorize(action)
        return canonical(action_dict(action))

    def commit(self, recording, trials):
        """Store a complete batch keyed by trusted recording content identity."""
        if not _digest(recording) or type(trials) not in (tuple, list) or not 1 <= len(trials) <= MAX_TRIALS:
            raise ValueError("Invalid contextual control recording")
        rows = []
        for trial in trials:
            if type(trial) is not ControlTrial:
                raise ValueError("Invalid contextual control trial")
            rows.append((trial.context.frame, trial.context.history, _schedule(trial.offsets_ms),
                         self._action(trial.action), canonical(trial.samples)))
        with closing(self.profile.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self.profile.check_environment(self.environment, db=db)
            db.execute("""CREATE TABLE IF NOT EXISTS contextual_control_recordings_v1(
                recording TEXT PRIMARY KEY,scope TEXT NOT NULL,trial_count INTEGER NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS contextual_control_trials_v1(
                recording TEXT NOT NULL,ordinal INTEGER NOT NULL,scope TEXT NOT NULL,
                frame TEXT NOT NULL,history TEXT NOT NULL,schedule TEXT NOT NULL,
                action TEXT NOT NULL,samples TEXT NOT NULL,PRIMARY KEY(recording,ordinal))""")
            db.execute("""CREATE INDEX IF NOT EXISTS contextual_control_match_v1
                ON contextual_control_trials_v1(scope,frame,history,schedule,action)""")
            old = db.execute("SELECT scope,trial_count FROM contextual_control_recordings_v1 WHERE recording=?",
                             (recording,)).fetchone()
            if old:
                if old != (self.scope, len(rows)):
                    raise ValueError("Recording already has different contextual control evidence")
                previous = db.execute("""SELECT frame,history,schedule,action,samples
                    FROM contextual_control_trials_v1 WHERE recording=? ORDER BY ordinal LIMIT ?""",
                    (recording, MAX_TRIALS+1)).fetchall()
                if previous != rows:
                    raise ValueError("Recording already has different contextual control evidence")
                return "already_committed"
            count = db.execute("SELECT COUNT(*) FROM contextual_control_recordings_v1").fetchone()[0]
            if count >= MAX_RECORDINGS:
                return "capacity"
            db.execute("INSERT INTO contextual_control_recordings_v1 VALUES (?,?,?)",
                       (recording, self.scope, len(rows)))
            db.executemany("INSERT INTO contextual_control_trials_v1 VALUES (?,?,?,?,?,?,?,?)",
                           ((recording, i, self.scope, *row) for i, row in enumerate(rows)))
        return "committed"

    def inspect(self, context, action, offsets_ms):
        """Compare exact context and post-settle schedules; abstain on uncertainty."""
        if action is None:
            raise ValueError("Inspect an actual action against passive controls")
        key = self._action(action)
        with closing(self.profile.connect()) as db:
            db.execute("BEGIN")
            self.profile.check_environment(self.environment, db=db)
            return _inspect_scoped(db, self.scope, context, key, offsets_ms)


def _inspect_scoped(db, scope, context, key, offsets_ms):
    """Report one exact contextual comparison in the caller's read snapshot."""
    schedule = _schedule(offsets_ms)
    report = dict(status="unknown_context", active_recordings=0, baseline_recordings=0,
                  observed_after=None, causal=False, reward_inferred=False, promotion=False,
                  dispatch_authority=False)
    if context is not None and type(context) is not ControlContext:
        raise ValueError("Invalid control context")
    if context is None:
        return report
    present = db.execute("SELECT 1 FROM sqlite_master WHERE name='contextual_control_trials_v1'").fetchone()
    rows = db.execute("""SELECT recording,action,CASE WHEN length(samples)<=560 THEN samples END
        FROM contextual_control_trials_v1 WHERE scope=? AND frame=? AND history=?
            AND schedule=? AND action IN (?, 'null') LIMIT ?""",
        (scope, context.frame, context.history, schedule, key,
         MAX_QUERY_TRIALS+1)).fetchall() if present else []
    if len(rows) > MAX_QUERY_TRIALS:
        return dict(report, status="comparison_budget")
    active, baseline = set(), set()
    active_targets, baseline_targets = set(), set()
    missing = active_unstable = baseline_unstable = False
    for recording, kind, raw in rows:
        samples = json.loads(raw) if raw is not None else None
        if (not _digest(recording) or type(samples) is not list or len(samples) != len(offsets_ms) or
                any(s is not None and not _digest(s) for s in samples)):
            raise ValueError("Invalid persisted contextual control evidence")
        passive = kind == "null"
        (baseline if passive else active).add(recording)
        if None in samples:
            missing = True
        elif len(set(samples)) != 1:
            if passive:
                baseline_unstable = True
            else:
                active_unstable = True
        else:
            (baseline_targets if passive else active_targets).add(samples[0])
    report.update(active_recordings=len(active), baseline_recordings=len(baseline))
    if missing:
        status = "unknown_observation"
    elif baseline_unstable or baseline_targets - {context.frame}:
        status = "passive_change"
    elif active_unstable or len(active_targets) > 1:
        status = "conflicting_observations"
    elif len(active) < MIN_RECORDINGS or len(baseline) < MIN_RECORDINGS:
        status = "insufficient_repeats"
    elif active_targets == {context.frame}:
        status = "no_observed_change"
    else:
        status = "observed_difference"
        report["observed_after"] = next(iter(active_targets))
    return dict(report, status=status)
