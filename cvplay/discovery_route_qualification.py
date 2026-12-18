"""Qualify a proof-only pinned route on a private in-process fixture."""
from collections import deque
from dataclasses import replace
from hashlib import sha256
import json
import os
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
_RESULT_BYTES = 4096
_RESULT_LIMIT_SECONDS = 15
# Keep the child startup private and independent of cwd, PYTHONPATH, site
# hooks and user-installed Python modules. Load only modules already chosen
# by the parent Python installation, not an import root from the manifest.
_SOCKET_GUARD = """
import sys
def _deny_socket(event, args):
    if event.startswith("socket."):
        raise PermissionError("Python sockets are disabled in fixture evaluation")
sys.addaudithook(_deny_socket)
"""
_BOOTSTRAP = _SOCKET_GUARD + """
from pathlib import Path
implementation_path, pillow_path = (Path(arg) for arg in sys.argv[1:3])
del sys.argv[1:3]
sys.path[:0] = [str(implementation_path.parent.parent), str(pillow_path.parent.parent)]
from PIL import Image
from cvplay import discovery_route_qualification
if (Path(discovery_route_qualification.__file__).resolve() != implementation_path
        or Path(Image.__file__).resolve() != pillow_path):
    raise RuntimeError("Unexpected qualification implementation")
discovery_route_qualification._worker()
"""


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
    summary = {k: run[k] for k in ("actions", "terminal", "stop", "elapsed_seconds",
                                    "reasoning_requests", "reasoning_actions", "route_qualification")}
    return dict(passed=passed, scope="built_in_offline_fixture_only", candidate_sha256=policy.digest,
                action_attempts=game._attempts, fixture_deliveries=actions,
                goal_observed=goal_observed, run=summary, native=False, game_qualified=False,
                approved_for_play=False, promotion=False)


def _worker():
    # Only the trusted isolated child receives paths in its private cwd; the
    # CLI accepts none. Profile and candidate are read-only to evaluation.
    root, path, digest, output = sys.argv[1:]
    encoded = json.dumps(_evaluate(Path(root), Path(path), digest), allow_nan=False).encode("utf-8")
    if len(encoded) > _RESULT_BYTES:
        raise ValueError("Offline route evaluator result exceeds its budget")
    with Path(output).open("xb") as handle:
        handle.write(encoded)


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate offline evaluator result field")
    return result


def _read_result(path, digest):
    data = _read_local_artifact(path, _RESULT_BYTES)
    if len(data) > _RESULT_BYTES:
        raise ValueError("Offline route evaluator result exceeds its budget")
    try:
        result = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError("Invalid offline route evaluator result") from exc
    denied = {"native", "game_qualified", "approved_for_play", "promotion"}
    if (type(result) is not dict or set(result) != denied | {"passed", "scope",
            "candidate_sha256", "action_attempts", "fixture_deliveries", "goal_observed", "run"}
            or any(result[k] is not False for k in denied)
            or result["scope"] != "built_in_offline_fixture_only" or result["candidate_sha256"] != digest
            or any(type(result[k]) is not bool for k in ("passed", "goal_observed"))):
        raise ValueError("Invalid offline route evaluator result")
    actions = [action_dict(a) for a in _ACTIONS]
    count, deliveries, run = result["action_attempts"], result["fixture_deliveries"], result["run"]
    if (type(count) is not int or not 0 <= count <= len(actions)
            or type(deliveries) is not list or len(deliveries) > count
            or deliveries != actions[:len(deliveries)]
            or type(run) is not dict or set(run) != {"actions", "terminal", "stop", "elapsed_seconds",
                    "reasoning_requests", "reasoning_actions", "route_qualification"}
            or type(run["actions"]) is not int or run["actions"] != count
            or type(run["terminal"]) is not bool
            or any(type(run[k]) is not int or run[k] != 0 for k in ("reasoning_requests", "reasoning_actions"))
            or type(run["elapsed_seconds"]) not in (int, float)
            or not 0 <= run["elapsed_seconds"] <= _RESULT_LIMIT_SECONDS
            or type(run["stop"]) is not str or run["stop"] not in (
                "fixture route complete", "deadline", "cancelled", "tick budget", "action budget",
                "terminal", "stale route before frame", "stale route postcondition", "route abstained",
                "unexpected_before", "unexpected_after", "unexpected_action", "delivery_not_confirmed",
                "stale_observation", "unfinished_step",
                "route recapture generation", "route recapture proposal_age", "route recapture capture_age",
                "route recapture geometry", "route recapture visual_change", "route admission deadline",
                "route admission proposal_age", "route admission capture_age")):
        raise ValueError("Invalid offline route evaluator trace")
    status = run["route_qualification"]
    complete = run["stop"] == "fixture route complete"
    if (type(status) is not dict or set(status) != {"status", "reason", "verified", "planned", "authority"}
            or status["status"] != ("complete" if complete else "abstained")
            or status["reason"] != (None if complete else run["stop"])
            or type(status["verified"]) is not int or not 0 <= status["verified"] <= len(deliveries)
            or type(status["planned"]) is not int or status["planned"] != len(actions)
            or status["authority"] != "descriptive_only"
            or result["goal_observed"] != (status["verified"] == len(actions))
            or complete != result["goal_observed"]
            or result["passed"] != (complete and result["goal_observed"] and run["terminal"]
                                    and deliveries == actions)):
        raise ValueError("Invalid offline route evaluator outcome")
    return result


def qualify_fixture():
    """Record, index and freeze in scratch, then replay in a fresh process."""
    with tempfile.TemporaryDirectory(prefix="cv-play-route-qualification-") as directory:
        root = Path(directory).resolve()
        try:
            frozen = _train_fixture(root)
        except sqlite3.Error as exc:
            raise ValueError("Offline route evidence could not be collected") from exc
        path = root / "frozen.json"
        path.write_bytes(frozen.data)
        db = root / "knowledge.sqlite3"
        database_sha = sha256(db.read_bytes()).digest()
        result_path = root / "result.json"
        # Python -I ignores PYTHON* settings and the caller's current
        # directory; -S also prevents sitecustomize or .pth execution.
        # Keep only SystemRoot/WINDIR for Windows process loading.
        child_env = {key: value for key, value in os.environ.items()
                     if os.name == "nt" and key.upper() in ("SYSTEMROOT", "WINDIR")}
        try:
            completed = subprocess.run(
                [sys.executable, "-I", "-B", "-S", "-c", _BOOTSTRAP,
                 str(Path(__file__).resolve()), str(Path(Image.__file__).resolve()),
                 str(root), str(path), frozen.digest, str(result_path)],
                cwd=root, env=child_env, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=_RESULT_LIMIT_SECONDS)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("Offline route evaluator timed out") from exc
        if completed.returncode:
            raise ValueError("Offline route evaluator failed")
        result = _read_result(result_path, frozen.digest)
        if (sha256(db.read_bytes()).digest() != database_sha or path.read_bytes() != frozen.data):
            raise ValueError("Offline route evaluator modified its frozen inputs")
        result["fresh_process"] = True
        result["inputs_unchanged"] = True
        return result
