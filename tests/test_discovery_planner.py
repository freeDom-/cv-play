import json
import subprocess
import sys

import pytest
from PIL import Image, ImageDraw

from cvplay.actions import ActionCapabilities
from cvplay.core import Action, Observation
from cvplay.discovery_evidence import import_recording
from cvplay.discovery_graph import suggest_route
from cvplay.discovery_planner import RouteGuard, replay_route
from cvplay.discovery_states import ORIGIN, _hash, index_session
from cvplay.storage import Profile, Recording


def screen(color, widget_x):
    im = Image.new("RGB", (100, 100), color)
    ImageDraw.Draw(im).rectangle((widget_x, 40, widget_x + 10, 52), fill="white")
    return Observation.from_image(im)


MENU, SETTINGS, GOAL, MODAL = (screen(c, x) for c, x in
                               (("red", 20), ("green", 35), ("blue", 45), ("black", 55)))
CAPS = ActionCapabilities(("enter", "escape", "down"))


def action(key):
    return {"kind": "tap", "key": key}


def state(frame, context):
    return f"{frame.digest}:{context}"


START = state(MENU, ORIGIN)
TARGET = state(GOAL, _hash([[SETTINGS.digest, action("escape")], [MENU.digest, action("down")]]))


def record(root, *, samples, alternate=None, shorten=False, wrong_key=False):
    profile = Profile(root)
    profile.bind_environment("windows")
    rec = Recording(root)
    rec.event("session_context", environment="windows", mode="explore")
    rec.event("configuration", mode="hybrid", action_capabilities=CAPS.describe())
    rec.event("initial_observation", frame=rec.frame(MENU))
    transitions = [
        (MENU, "down" if wrong_key else "enter", SETTINGS if alternate is None else alternate),
        (SETTINGS, "escape", MENU), (MENU, "down", GOAL),
    ]
    if alternate is not None or shorten:
        transitions = transitions[:1]
    for step, (before, key, after) in enumerate(transitions):
        rec.event("action_request", step=step, key=key, action=action(key), before=rec.frame(before))
        rec.event("action_result", step=step, after=rec.frame(after), terminal=False)
        if step == 0:
            for _ in range(samples):
                rec.event("temporal_sample", step=step, frame=rec.frame(after))
    rec.event("session_end", steps=len(transitions), stop="action budget")
    assert import_recording(root, rec.id, "menu-fixture")["status"] == "imported"
    index_session(root, rec.id)
    return rec.id


def test_replay_cli_guarded_route_with_back_path(tmp_path):
    a, b, trial = (record(tmp_path, samples=i) for i in range(3))
    proc = subprocess.run([sys.executable, "-m", "cvplay.discovery_planner",
                           "--profile", str(tmp_path), "--training", a, b,
                           "--trial", trial, "--goal", TARGET],
                          check=True, capture_output=True, text=True)
    assert json.loads(proc.stdout) == dict(trial=trial, status="complete", reason=None, verified=3,
                                           planned=3, authority="descriptive_only")
    with pytest.raises(ValueError, match="separate"):
        replay_route(tmp_path, [a, b], a, TARGET)


@pytest.mark.parametrize(("alternate", "shorten", "wrong_key", "status", "reason", "verified"), [
    (MODAL, False, False, "abstained", "unexpected_after", 0),
    (screen("green", 37), False, False, "abstained", "unexpected_after", 0),
    (None, True, False, "incomplete", "trial_ended_before_goal", 1),
    (None, False, True, "abstained", "unexpected_action", 0),
])
def test_unseen_modal_layout_or_wrong_delivery_is_not_navigation(tmp_path, alternate, shorten,
                                                               wrong_key, status, reason, verified):
    a, b = (record(tmp_path, samples=i) for i in range(2))
    trial = record(tmp_path, samples=2, alternate=alternate, shorten=shorten, wrong_key=wrong_key)
    report = replay_route(tmp_path, [a, b], trial, TARGET)
    assert (report["status"], report["reason"], report["verified"]) == (status, reason, verified)


def test_one_proposal_per_delivery_and_fresh_observation(tmp_path):
    a, b = (record(tmp_path, samples=i) for i in range(2))
    candidate = suggest_route(tmp_path, [a, b], START, TARGET)
    expected = candidate["steps"][0]["expected_after"]

    guard = RouteGuard(candidate, CAPS)
    assert guard.propose(START, 1) == Action("enter")
    assert guard.propose(START, 2) is None
    assert guard.report["reason"] == "unfinished_step"
    assert not guard.verify(expected, 3)

    guard = RouteGuard(candidate, CAPS)
    assert guard.propose(START, 1) == Action("enter")
    guard.acknowledge(Action("enter"), delivered=True)
    assert not guard.verify(expected, 1)
    assert guard.report["reason"] == "stale_observation"

    guard = RouteGuard(candidate, CAPS)
    assert guard.propose(START, 1) == Action("enter")
    guard.acknowledge(Action("enter"), delivered=False)
    assert guard.propose(START, 2) is None
    assert guard.report["reason"] == "delivery_not_confirmed"

    with pytest.raises(ValueError, match="allowlist"):
        RouteGuard(candidate, ActionCapabilities(("enter", "down")))
