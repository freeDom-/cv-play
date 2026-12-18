"""Qualify a proof-only pinned route on a private in-process fixture."""
from collections import deque
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sqlite3
import sys
import tempfile
import threading
import time

from PIL import Image, ImageDraw

from .actions import ActionCapabilities, ExtendedAction, action_dict
from .core import Action, Observation, Outcome
from .discovery_candidate_route import MAX_BYTES, compile_candidate_route, verify_candidate_route
from .discovery_evidence import import_recording
from .discovery_planner import RouteGuard
from .discovery_route_holdout import _read_local_artifact
from .discovery_route_receipts import make_route_receipt
from .discovery_states import ORIGIN, VERSION, _hash, index_session
from .hybrid import run_hybrid
from .storage import Profile, Recording

_SIZE = (64, 48)
_GEOMETRY = (0, 0, *_SIZE)
_GAME = "route-qualification"
# Use the existing native-shaped evidence format inside the disposable
# fixture profile. This label is NOT evidence of a backend capture or input.
_EVIDENCE_FORMAT_ENV = "linux-x11"
_TAP = Action("enter")
_IDLE = Action("up")
_CLICK = ExtendedAction.parse(dict(kind="click", point=[.75, .625], button="left"))
_ACTIONS = (_TAP, _CLICK)
_CAPS = ActionCapabilities(("enter", "up"), ("click",), ("left",))
_SCOPE = _hash([VERSION, dict(game=_GAME, environment=_EVIDENCE_FORMAT_ENV,
                image_size=list(_SIZE), capture_size=list(_SIZE), capture_region=None,
                action_capabilities=_CAPS.describe())])
_FIXTURE_OWNER = object()


def _screen(index):
    image = Image.new("RGB", _SIZE, ("navy", "darkgreen", "purple", "maroon")[index])
    draw = ImageDraw.Draw(image)
    draw.text((3, 3), ("MENU", "READY", "GOAL", "ERROR")[index], fill="white")
    if index == 1:
        draw.rectangle((38, 21, 58, 39), fill="yellow")
    return Observation.from_image(image)


class _QualificationGame:
    """Closed in-process environment, incapable of OS capture or input."""

    allowed_keys = _CAPS.keys
    action_capabilities = _CAPS

    def __init__(self, owner, *, flash=None, fault=None):
        if owner is not _FIXTURE_OWNER:
            raise ValueError("Route qualification owns its only environment")
        self._owner_thread = threading.get_ident()
        self._state = self._captures = 0
        self._flash = flash
        self._fault = fault
        self._flash_pending = self._closed = False
        self._attempts = 0
        self._delivered = []

    def _active(self):
        if threading.get_ident() != self._owner_thread or self._closed:
            raise RuntimeError("Qualification environment is not active on its owner thread")

    def observe(self):
        self._active()
        self._captures += 1
        if self._fault == "stale_recapture" and self._captures == 2:
            time.sleep(.15)
        state = self._state
        if self._fault == "changed_recapture" and self._captures == 2:
            state = 3
        if self._flash_pending:
            self._flash_pending = False
            obs = Observation.from_image(Image.new("RGB", _SIZE, self._flash))
        else:
            obs = _screen(state)
        if self._fault == "stale_postcondition" and self._captures == 3:
            time.sleep(.15)
        return replace(obs, geometry=_GEOMETRY)

    def act(self, action):
        self._active()
        _CAPS.authorize(action)
        self._attempts += 1
        if self._fault == "refused_delivery":
            return Outcome()
        before = _screen(self._state).digest
        if action == _IDLE:
            self._delivered.append((before, action))
        elif self._state < 2 and action == _ACTIONS[self._state]:
            self._delivered.append((before, action))
            self._state = 3 if self._fault == "wrong_postcondition" else self._state + 1
            self._flash_pending = self._state == 1 and self._flash is not None
        return Outcome(terminal=self._state == 2)

    def close(self):
        self._closed = True


class _QualificationRoute:
    """Only Scheduler + private fixture; no object confers input authority."""

    def __init__(self, owner, env, root, data, digest):
        if owner is not _FIXTURE_OWNER or type(env) is not _QualificationGame:
            raise ValueError("Route qualification is fixture-only")
        checked = verify_candidate_route(root, data, expected_digest=digest,
                                         expected_scope_sha256=_SCOPE)
        route = json.loads(checked.data)["route_receipt"]
        self.env = env
        self.digest = checked.digest
        self.guard = RouteGuard(dict(route, status="candidate"), _CAPS)
        self.trail = deque(((before, action_dict(action)) for before, action in env._delivered), maxlen=2)
        self.consumed = len(env._delivered)
        self.started = False

    def start(self, env, caps, max_actions):
        if (self.started or type(env) is not _QualificationGame or env is not self.env
                or caps != _CAPS or max_actions != self.guard.report["planned"]):
            raise ValueError("Invalid fixture route scope or budget")
        self.started = True

    def _key(self, frame):
        if frame.observation.geometry != _GEOMETRY:
            raise ValueError("Qualification capture geometry changed")
        history = _hash(list(self.trail)) if self.trail else ORIGIN
        return f"{frame.digest}:{history}"

    def propose(self, frame):
        return self.guard.propose(self._key(frame), frame.sequence)

    def postcondition(self, before, action, after):
        # The exact fixture records delivery independently of env.act's
        # normal return. A native transport acknowledgement is not this proof.
        delivered = self.env._delivered[self.consumed:] == [(before.digest, action)]
        self.guard.acknowledge(action, delivered=delivered)
        if delivered:
            self.consumed += 1
            self.trail.append((before.digest, action_dict(action)))
        return self.guard.verify(self._key(after), after.sequence)

    def stop(self, reason):
        self.guard._stop(reason)

    def report(self):
        return self.guard.report


def _train_fixture(root):
    Profile(root).bind_environment(_EVIDENCE_FORMAT_ENV)
    sessions = []
    for flash in ("red", "orange", "pink"):
        game = _QualificationGame(_FIXTURE_OWNER, flash=flash)
        log = Recording(root)
        log.event("session_context", environment=_EVIDENCE_FORMAT_ENV, mode="explore")
        log.event("configuration", mode="hybrid", action_capabilities=_CAPS.describe())
        log.event("initial_observation", frame=log.frame(game.observe()), geometry=_GEOMETRY)
        for step, action in enumerate(_ACTIONS):
            log.event("action_request", step=step, key=action.key, action=action_dict(action),
                      before=log.frame(game.observe()), geometry=_GEOMETRY)
            outcome = game.act(action)
            log.event("action_result", step=step, after=log.frame(game.observe()),
                      terminal=outcome.terminal, geometry=_GEOMETRY)
            if step == 0:
                log.event("temporal_sample", step=step, frame=log.frame(game.observe()), geometry=_GEOMETRY)
        log.event("session_end", steps=len(_ACTIONS), stop="terminal", terminal=True)
        game.close()
        if import_recording(root, log.id, _GAME)["status"] != "imported":
            raise ValueError("Qualification source traces must be distinct")
        index_session(root, log.id)
        sessions.append(log.id)
    a, b, goal = (_screen(i).digest for i in range(3))
    start = f"{a}:{ORIGIN}"
    context = _hash([[a, action_dict(_TAP)], [b, action_dict(_CLICK)]])
    receipt = make_route_receipt(root, sessions[:2], start, f"{goal}:{context}")
    return compile_candidate_route(root, receipt.data, receipt_sha256=receipt.digest,
                                  expected_scope_sha256=_SCOPE, trial=sessions[-1])


def _reject_reasoning(*args, **kwargs):
    raise RuntimeError("Reasoning is disabled for pinned route qualification")


def _evaluate(root, path, digest, *, fault=None):
    game = _QualificationGame(_FIXTURE_OWNER, fault=fault)
    if fault == "wrong_history":
        game.act(_IDLE)
    policy = _QualificationRoute(_FIXTURE_OWNER, game, root, _read_local_artifact(path, MAX_BYTES), digest)
    cancelled = (lambda: game._captures >= 2) if fault == "cancelled" else None
    run = run_hybrid(game, (), _reject_reasoning, seconds=2, interval_ms=10,
                     max_age_ms=100, max_actions=len(_ACTIONS), max_requests=0,
                     expected_capabilities=_CAPS, cancelled=cancelled,
                     session_mode="evaluate", _route_qualification=policy)
    actions = [action_dict(action) for _, action in game._delivered]
    goal_observed = run["route_qualification"]["verified"] == len(_ACTIONS)
    passed = (goal_observed and run["terminal"] and run["stop"] == "fixture route complete"
              and game._attempts == len(_ACTIONS)
              and actions == [action_dict(action) for action in _ACTIONS]
              and run["reasoning_requests"] == run["reasoning_actions"] == 0)
    return dict(passed=passed, scope="built_in_offline_fixture_only", candidate_sha256=policy.digest,
                action_attempts=game._attempts, fixture_deliveries=actions,
                goal_observed=goal_observed, run=run, native=False, game_qualified=False,
                approved_for_play=False, promotion=False)


def _worker():
    # Entry point for the fresh evaluator process. Reads pins only; no
    # environment, game window, backend or model may be chosen by an input.
    root, path, digest = sys.argv[1:]
    print(json.dumps(_evaluate(Path(root), Path(path), digest)))


def qualify_fixture():
    """Record, index and freeze in scratch, then replay in a fresh process."""
    with tempfile.TemporaryDirectory(prefix="cv-play-route-qualification-") as directory:
        root = Path(directory)
        try:
            frozen = _train_fixture(root)
        except sqlite3.Error as exc:
            raise ValueError("Offline route evidence could not be collected") from exc
        path = root / "frozen.json"
        path.write_bytes(frozen.data)
        db = root / "knowledge.sqlite3"
        database_sha = sha256(db.read_bytes()).digest()
        try:
            completed = subprocess.run(
                [sys.executable, "-B", "-c", "from cvplay.discovery_route_qualification import _worker; _worker()",
                 str(root), str(path), frozen.digest], capture_output=True, text=True, timeout=15)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("Offline route evaluator timed out") from exc
        if completed.returncode:
            raise ValueError("Offline route evaluator failed")
        result = json.loads(completed.stdout)
        if (sha256(db.read_bytes()).digest() != database_sha or path.read_bytes() != frozen.data):
            raise ValueError("Offline route evaluator modified its frozen inputs")
        result["fresh_process"] = True
        result["inputs_unchanged"] = True
        return result
