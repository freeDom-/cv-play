import json
import subprocess
import sys

import pytest
from PIL import Image, ImageDraw

from cvplay.actions import ActionCapabilities
from cvplay.core import Observation
from cvplay.discovery_evidence import import_recording
from cvplay.discovery_graph import suggest_route
from cvplay.discovery_states import ORIGIN, _hash, index_session
from cvplay.storage import Profile, Recording


def screen(color, moved=False):
    image = Image.new("RGB", (100, 100), color)
    if moved:
        ImageDraw.Draw(image).rectangle((67, 55, 74, 62), fill="white")
    return Observation.from_image(image)


SCREENS = [screen(color) for color in ("red", "green", "blue", "black")]
A, B, C, D = SCREENS
LEFT, ENTER = ({"kind": "tap", "key": k} for k in ("left", "enter"))


def trace(root, *, game="fixture-menu", end=C, alternate=False, pause=False):
    profile = Profile(root)
    profile.bind_environment("windows")
    rec = Recording(root)
    rec.event("session_context", environment="windows", mode="explore")
    rec.event("configuration", mode="hybrid",
              action_capabilities=ActionCapabilities(("left", "enter")).describe())
    rec.event("initial_observation", frame=rec.frame(A))
    if pause:
        # Distinguish the independent evidence payload even on a coarse clock.
        rec.event("action_request", step=0, key="left", action=LEFT, before=rec.frame(A))
        rec.event("action_result", step=0, after=rec.frame(B), terminal=False)
        rec.event("temporal_sample", step=0, frame=rec.frame(B))
    else:
        rec.event("action_request", step=0, key="left", action=LEFT, before=rec.frame(A))
        rec.event("action_result", step=0, after=rec.frame(D if alternate else B), terminal=False)
    rec.event("action_request", step=1, key="enter", action=ENTER,
              before=rec.frame(D if alternate else B))
    rec.event("action_result", step=1, after=rec.frame(end), terminal=False)
    rec.event("session_end", steps=2, stop="action budget")
    assert import_recording(root, rec.id, game)["status"] == "imported"
    index_session(root, rec.id)
    return rec.id


START = f"{A.digest}:{ORIGIN}"
GOAL = f"{C.digest}:" + _hash([[A.digest, LEFT], [B.digest, ENTER]])


def test_two_independent_traces_plan_route_and_restart(tmp_path):
    a = trace(tmp_path)
    assert suggest_route(tmp_path, [a], START, GOAL)["status"] == "no_supported_route"
    b = trace(tmp_path, pause=True)
    out = subprocess.run([sys.executable, "-m", "cvplay.cli", "--profile", str(tmp_path),
                          "discovery-route", "--sessions", a, b, "--start", START,
                          "--goal", GOAL], check=True, text=True, capture_output=True)
    result = json.loads(out.stdout)
    assert result["status"] == "candidate" and result["authority"] == "descriptive_only"
    first, second = result["steps"]
    assert first["before"] == START and second["expected_after"] == GOAL
    assert first["expected_after"] == second["before"]
    assert first["sessions"] == second["sessions"] == sorted((a, b))
    assert suggest_route(tmp_path, [a, b], START, GOAL, max_hops=1)["status"] == "no_supported_route"


def test_competing_modal_or_unknown_state_abstains(tmp_path):
    a, b = trace(tmp_path), trace(tmp_path, pause=True)
    assert suggest_route(tmp_path, [a, b], START, GOAL)["status"] == "candidate"
    other = trace(tmp_path, alternate=True)
    assert suggest_route(tmp_path, [a, b, other], START, GOAL)["status"] == "no_supported_route"
    unknown = screen("gray", moved=True)
    assert suggest_route(tmp_path, [a, b], f"{unknown.digest}:{ORIGIN}", GOAL)["status"] == "unknown"


def test_cannot_mix_scopes_or_reuse_duplicate_support(tmp_path):
    a = trace(tmp_path)
    b = trace(tmp_path, game="second-game", pause=True)
    with pytest.raises(ValueError, match="different discovery scopes"):
        suggest_route(tmp_path, [a, b], START, GOAL)
    with pytest.raises(ValueError, match="distinct indexed sessions"):
        suggest_route(tmp_path, [a, a], START, GOAL)
