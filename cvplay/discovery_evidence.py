"""Opt-in import of bounded, descriptive visual evidence from native training."""
from contextlib import closing
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import sqlite3

from PIL import Image

from .actions import ActionCapabilities, ExtendedAction, action_dict
from .capture_region import validate_region
from .core import Action, MAX_FRAME_BYTES
from .native_backend import NATIVE_ENVIRONMENTS
from .storage import canonical
from .temporal import FRAME, ID, MAX_DATA_BYTES, MAX_STEPS, _events_from_stream, _time

MAX_IMPORTS = 256
MAX_INDEX_BYTES = 32 * 1024 * 1024
MAX_IMPORT_BYTES = 1024 * 1024
MAX_DECODED_PIXELS = 128 * 1024 * 1024
GAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


def _member(parent, name, *, directory=False):
    path = parent / name
    # Refuse symlinked members and junctions outside the resolved parent.
    if path.resolve() != path or not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f"Missing or unsafe recording member: {name}")
    return path


def _capabilities(raw):
    fields = ("keys", "extended", "buttons")
    if (type(raw) is not dict or any(type(raw.get(k)) is not list or
            len(raw[k]) > 64 or any(type(v) is not str for v in raw[k]) for k in fields)):
        raise ValueError("Invalid recorded action capabilities")
    caps = ActionCapabilities(*(tuple(raw[k]) for k in fields))
    if canonical(caps.describe()) != canonical(raw):
        raise ValueError("Unsupported recorded action capabilities")
    return caps


def _action(raw, key, caps):
    if type(raw) is dict and raw.get("kind") == "tap" and set(raw) == {"kind", "key"}:
        action = Action(raw["key"])
    else:
        action = ExtendedAction.parse(raw)
    caps.authorize(action)
    if action.key != key:
        raise ValueError("Recorded action key does not match the structured action")
    return action_dict(action)


def _geometry(raw):
    if raw is None:
        return None
    if (type(raw) is not list or len(raw) != 4 or
            any(type(n) is not int or abs(n) > 10**6 for n in raw) or
            raw[0] >= raw[2] or raw[1] >= raw[3]):
        raise ValueError("Invalid recorded geometry")
    return [raw[2] - raw[0], raw[3] - raw[1]]


def _read_recording(root, session, game, *, on_frame=None):
    """Adapt single screenshots and stored temporal keyframes, without capture."""
    sessions = _member(root, "sessions", directory=True)
    directory = _member(sessions, session, directory=True)
    # Resolve the traditional log path first, as before. The same parser can
    # instead be fed by a descriptor-pinned reader for raw route verification.
    log = _member(directory, "events.jsonl")

    def open_member(name):
        return (log if name == "events.jsonl" else _member(directory, name)).open("rb")

    with open_member("events.jsonl") as stream:
        return _read_open_recording(stream, open_member, game, on_frame=on_frame)


def _read_open_recording(log, open_member, game, *, on_frame=None, on_frame_png=None, budget=None):
    """Parse the shared v1 log semantics with member access supplied by the caller."""
    frames = {}
    byte_budget = MAX_DATA_BYTES
    pixel_budget = MAX_DECODED_PIXELS
    shape = None
    initial = context = caps = pending = end = None
    actions = []
    last_elapsed = -1
    terminal = False
    size_scope = None
    target_seen = False

    def frame(event, field, role, elapsed):
        nonlocal byte_budget, pixel_budget, shape, size_scope
        name = event.get(field)
        if type(name) is not str or not FRAME.fullmatch(name):
            raise ValueError("Invalid recorded frame reference")
        if budget is not None:
            budget.charge_ref()
        if name not in frames:
            limit = min(MAX_FRAME_BYTES, byte_budget)
            with open_member(name) as handle:
                png = handle.read(limit + 1)
            if len(png) > limit:
                raise ValueError("Recorded frames exceed byte budget")
            if sha256(png).hexdigest() != name[:-4]:
                raise ValueError("Recorded frame hash mismatch")
            try:
                with Image.open(BytesIO(png), formats=["PNG"]) as image:
                    if not 1 <= image.width <= 1280 or not 1 <= image.height <= 960 or getattr(image, "is_animated", False):
                        raise ValueError("Invalid recorded PNG dimensions or format")
                    pixels = image.width * image.height
                    if pixels > pixel_budget:
                        raise ValueError("Recorded frames exceed decoded pixel budget")
                    pixel_budget -= pixels
                    if budget is not None:
                        budget.charge_pixels(pixels)
                    size = list(image.size)
                    image.verify()
                with Image.open(BytesIO(png), formats=["PNG"]) as image:
                    image.load()
                    if on_frame is not None:
                        on_frame(name[:-4], image)
                    if on_frame_png is not None:
                        on_frame_png(name[:-4], png, image)
            except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
                raise ValueError("Invalid recorded PNG") from exc
            frames[name] = size
            byte_budget -= len(png)
        geometry = _geometry(event.get("geometry"))
        if shape is None:
            shape, size_scope = frames[name], geometry
        if frames[name] != shape or geometry != size_scope:
            raise ValueError("Capture geometry changed within the recording")
        return {"sha256": name[:-4], "elapsed": elapsed, "role": role}

    on_event = budget.charge_event if budget is not None else None
    for index, event in enumerate(_events_from_stream(log, on_event=on_event)):
        kind = event["event"]
        elapsed = _time(event.get("elapsed"))
        if elapsed < last_elapsed or end is not None:
            raise ValueError("Invalid recording event order")
        last_elapsed = elapsed
        if (index == 0) != (kind == "session_start"):
            raise ValueError("Missing or repeated recording start")
        if kind == "session_context":
            if context is not None or caps is not None:
                raise ValueError("Duplicate or misplaced session scope")
            if event.get("environment") not in NATIVE_ENVIRONMENTS or event.get("mode") not in ("explore", "learn"):
                raise ValueError("Import requires an explicit native explore or learn recording")
            validate_region(event.get("capture_region"))
            context = event
        elif kind == "native_target":
            if context is None or caps is not None or target_seen:
                raise ValueError("Native target changed inside the recording")
            target_seen = True
        elif kind == "configuration":
            if context is None or caps is not None or event.get("mode") != "hybrid":
                raise ValueError("Missing or conflicting native configuration")
            if event.get("session_mode", context["mode"]) != context["mode"]:
                raise ValueError("Session mode changed inside the recording")
            caps = _capabilities(event.get("action_capabilities"))
        elif kind == "initial_observation":
            if initial is not None or caps is None:
                raise ValueError("Missing scope or duplicate initial observation")
            initial = frame(event, "frame", "initial", elapsed)
            terminal = event.get("terminal", False)
            if type(terminal) is not bool:
                raise ValueError("Invalid terminal flag")
        elif kind == "action_request":
            if initial is None or pending is not None or terminal or len(actions) >= MAX_STEPS:
                raise ValueError("Incomplete or oversized action sequence")
            if type(event.get("step")) is not int or event["step"] != len(actions):
                raise ValueError("Unordered action sequence")
            pending = {"step": event["step"], "action": _action(event.get("action"), event.get("key"), caps),
                       "frames": [frame(event, "before", "before", elapsed)]}
        elif kind == "action_result":
            if pending is None or type(event.get("step")) is not int or event["step"] != pending["step"]:
                raise ValueError("Unpaired action result")
            terminal = event.get("terminal", False)
            if type(terminal) is not bool:
                raise ValueError("Invalid terminal flag")
            reward, source = event.get("reward"), event.get("reward_source", "native")
            if source not in ("native", "visual_proxy") or (reward is not None and
                    (type(reward) not in (int, float) or not -1e100 <= reward <= 1e100)):
                raise ValueError("Invalid recorded reward")
            pending["frames"].append(frame(event, "after", "result", elapsed))
            pending.update(reward=reward, reward_source=source if reward is not None else "unknown", terminal=terminal)
            actions.append(pending)
            pending = None
        elif kind == "temporal_sample":
            if (not actions or pending is not None or terminal or type(event.get("step")) is not int or
                    event["step"] != actions[-1]["step"] or len(actions[-1]["frames"]) >= 6):
                raise ValueError("Unpaired or oversized frame window")
            actions[-1]["frames"].append(frame(event, "frame", "passive", elapsed))
        elif kind in ("action_skipped", "session_error"):
            raise ValueError("Interrupted or incomplete recording cannot be imported")
        elif kind == "session_end":
            if (initial is None or pending is not None or type(event.get("steps")) is not int or
                    event["steps"] != len(actions) or event.get("watchdog_stop") is True or
                    type(event.get("stop")) is not str or event["stop"] in ("cancelled", "interrupted") or
                    ("terminal" in event and event["terminal"] is not terminal)):
                raise ValueError("Interrupted or incomplete recording cannot be imported")
            end = event
    if end is None:
        raise ValueError("Recording did not complete")
    scope = {"game": game, "environment": context["environment"],
             "capture_region": validate_region(context.get("capture_region")),
             "image_size": shape, "capture_size": size_scope, "action_capabilities": caps.describe()}
    result = {"schema_version": 1, "scope": scope, "mode": context["mode"],
              "source": "native_recording", "clock": "recording_elapsed_seconds",
              "initial": initial, "actions": actions}
    return result, context.get("remember_controls") is True


def import_recording(root, session, game):
    """Validate before opening the existing profile DB; commit references, not pixels."""
    if type(session) is not str or not ID.fullmatch(session):
        raise ValueError("Invalid session identifier")
    if type(game) is not str or not GAME.fullmatch(game):
        raise ValueError("Invalid discovery game identifier (use lowercase letters, digits, hyphens or underscores)")
    root = Path(root).resolve()
    body, remember_controls = _read_recording(root, session, game)
    scope = body["scope"]
    data = canonical(body)
    # Match exact copied evidence even when copied under another session UUID.
    identity = sha256(canonical({k: v for k, v in body.items() if k not in ("scope", "mode")}).encode()).hexdigest()
    data_bytes = len(data.encode())
    if data_bytes > MAX_IMPORT_BYTES:
        raise ValueError("Discovery evidence exceeds import budget")
    database = _member(root, "knowledge.sqlite3")
    with closing(sqlite3.connect(database.as_uri() + "?mode=rw", uri=True, timeout=10)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        meta = db.execute("SELECT value FROM metadata WHERE key='environment'").fetchone()
        if meta != (scope["environment"],):
            raise ValueError("Recording does not match the native profile environment")
        # A ledger link is informational only; it is not an independent trial.
        ledger = False
        if remember_controls and db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_control_observations'").fetchone():
            from .native_control_memory import control_scope
            ledger = db.execute("SELECT 1 FROM native_control_observations WHERE session=? AND scope=?",
                                (session, control_scope(_capabilities(scope["action_capabilities"]),
                                                         scope["capture_region"], scope["environment"]))).fetchone() is not None
        db.execute("""CREATE TABLE IF NOT EXISTS discovery_recordings_v1(
            session TEXT PRIMARY KEY, digest TEXT NOT NULL UNIQUE,
            evidence TEXT NOT NULL, evidence_bytes INTEGER NOT NULL,
            control_ledger_link INTEGER NOT NULL)""")
        old = db.execute("""SELECT session,evidence,control_ledger_link FROM discovery_recordings_v1
            WHERE session=? OR digest=? ORDER BY session=? DESC LIMIT 1""",
            (session, identity, session)).fetchone()
        source_session = session
        if old is not None:
            if old[1] != data:
                raise ValueError("Duplicate recording has different evidence or scope")
            source_session = old[0]
            ledger = bool(old[2])
            status = "already_imported" if source_session == session else "duplicate"
        else:
            count, used = db.execute("SELECT COUNT(*),COALESCE(SUM(evidence_bytes),0) FROM discovery_recordings_v1").fetchone()
            if count >= MAX_IMPORTS or used + data_bytes > MAX_INDEX_BYTES:
                raise ValueError("Discovery import capacity reached; no evidence was deleted")
            db.execute("INSERT INTO discovery_recordings_v1 VALUES (?,?,?,?,?)",
                       (session, identity, data, data_bytes, ledger))
            status = "imported"
    return {"schema_version": 1, "session": session, "status": status, "source_session": source_session, "scope": scope,
            "actions": len(body["actions"]), "control_ledger_link": ledger,
            "promotion": False}
