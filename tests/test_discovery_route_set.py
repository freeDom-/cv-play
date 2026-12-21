from contextlib import closing, contextmanager
from hashlib import sha256
import json
import sqlite3
import subprocess
import sys

import pytest
from PIL import Image

from cvplay import discovery_route_set
from cvplay.actions import ActionCapabilities, ExtendedAction
from cvplay.core import Observation
from cvplay.discovery_candidate_route import compile_candidate_route
from cvplay.discovery_evidence import import_recording
from cvplay.discovery_route_receipts import make_route_receipt
from cvplay.discovery_route_set import compile_route_set, propose_route_step
from cvplay.discovery_states import ORIGIN, _contexts, _evidence, _hash, index_session
from cvplay.storage import Profile, Recording, canonical

ENTER = {"kind": "tap", "key": "enter"}
UP = {"kind": "tap", "key": "up"}
CLICK = {"kind": "click", "point": [.5, .5], "button": "left"}
CAPS = ActionCapabilities(("enter", "up"), ("click",), ("left",))
RGB = ("red", "green", "blue", "yellow", "magenta", "cyan", "violet", "white", "gray")
IMAGES = [Observation.from_image(Image.new("RGB", (20, 20), color)) for color in RGB]
A, B, C, D, OTHER_START, TRIAL_1, TRIAL_2, TRIAL_3, MISMATCH = range(len(IMAGES))
START = f"{IMAGES[A].digest}:{ORIGIN}"
ALTERNATE_START = f"{IMAGES[OTHER_START].digest}:{ORIGIN}"
GOAL = f"{IMAGES[D].digest}:" + _hash([[IMAGES[B].digest, CLICK], [IMAGES[C].digest, ENTER]])
PATH = ((A, ENTER, B), (B, CLICK, C), (C, ENTER, D))
ALTERNATE = ((OTHER_START, UP, B), *PATH[1:])
CHOICE = ((A, UP, B), *PATH[1:])


def encode(value):
    return canonical(value).encode("utf-8")


def record(root, path, *, transient=None, capture_width=20):
    rec = Recording(root)
    geometry = [2, 3, 2 + capture_width, 23]
    rec.event("session_context", environment="windows", mode="explore")
    rec.event("configuration", mode="hybrid", action_capabilities=CAPS.describe())
    start = rec.frame(IMAGES[path[0][0]])
    rec.event("initial_observation", frame=start, geometry=geometry)
    for i, (before, action, after) in enumerate(path):
        before, after = rec.frame(IMAGES[before]), rec.frame(IMAGES[after])
        key = action["key"] if "key" in action else ExtendedAction.parse(action).key
        rec.event("action_request", step=i, action=action, key=key, before=before, geometry=geometry)
        if i == 0 and transient is not None:
            rec.event("action_result", step=i, after=rec.frame(IMAGES[transient]), geometry=geometry)
            rec.event("temporal_sample", step=i, frame=after, geometry=geometry)
        else:
            rec.event("action_result", step=i, after=after, geometry=geometry)
    rec.event("session_end", steps=len(path), stop="action budget")
    assert import_recording(root, rec.id, "route-set-fixture")["status"] == "imported"
    index_session(root, rec.id)
    return rec.id


@pytest.fixture
def root(tmp_path):
    Profile(tmp_path).bind_environment("windows")
    return tmp_path


def bundle(root, path=PATH, *, transient=TRIAL_1, extra=(), sources=None, capture_width=20):
    if sources is None:
        # Distinct owned recorded trajectories, not duplicated files.
        sources = [record(root, path, capture_width=capture_width),
                   record(root, path, capture_width=capture_width, transient=MISMATCH)]
    start = f"{IMAGES[path[0][0]].digest}:{ORIGIN}"
    trial = record(root, path, transient=transient, capture_width=capture_width)
    receipt = make_route_receipt(root, [*sources, *extra], start, GOAL)
    pin = json.loads(receipt.data)["discovery_scope_sha256"]
    candidate = compile_candidate_route(root, receipt.data, receipt_sha256=receipt.digest,
                                        expected_scope_sha256=pin, trial=trial)
    return (candidate.data, candidate.digest), pin, sources


def empty(start=START, current=None):
    return dict(start=start, current=start if current is None else current, steps=[])


def proposal(plan, pin, prefix):
    return propose_route_step(plan.data, encode(prefix), expected_digest=plan.digest,
                              expected_scope_sha256=pin, goal=GOAL)


def recorded_prefix(path, count):
    # Derive context only from actual declared observed images and actions.
    trail, context, steps = [], ORIGIN, []
    start = f"{IMAGES[path[0][0]].digest}:{context}"
    for left, action, right in path[:count]:
        before = f"{IMAGES[left].digest}:{context}"
        trail.append([IMAGES[left].digest, action])
        context = _hash(trail[-2:])
        steps.append(dict(before=before, action=action,
                          expected_after=f"{IMAGES[right].digest}:{context}"))
    return dict(start=start, current=steps[-1]["expected_after"] if steps else start, steps=steps)


def test_same_proposal_collapses_without_counting_member_order(root, monkeypatch):
    first, pin, sources = bundle(root)
    second, _, _ = bundle(root, sources=sources, transient=TRIAL_2)
    snapshots = []
    real = discovery_route_set._snapshot

    @contextmanager
    def once(path):
        snapshots.append(path)
        with real(path) as db:
            yield db

    monkeypatch.setattr(discovery_route_set, "_snapshot", once)
    plan = compile_route_set(root, [first, second], expected_scope_sha256=pin, goal=GOAL)
    assert snapshots == [root]
    assert plan == compile_route_set(root, [second, first], expected_scope_sha256=pin, goal=GOAL)
    for n, (_, action, _) in enumerate(PATH):
        check = proposal(plan, pin, recorded_prefix(PATH, n))
        assert check["status"] == "proposal" and check["proposal"]["action"] == action
        assert check["proposal"]["expected_after"] == recorded_prefix(PATH, n + 1)["current"]
        assert not any(check[k] for k in ("chronology_verified", "verified_delivery", "screen_content_verified",
                                          "executable", "approved_for_play"))
    assert proposal(plan, pin, recorded_prefix(PATH, len(PATH)))["status"] == "matched_goal_state"


def test_distinct_routes_require_exact_start_and_full_history(root):
    first, pin, _ = bundle(root)
    alternate, _, _ = bundle(root, ALTERNATE, transient=TRIAL_3)
    plan = compile_route_set(root, [first, alternate], expected_scope_sha256=pin, goal=GOAL)
    assert proposal(plan, pin, empty(ALTERNATE_START))["proposal"]["action"] == UP
    first_prefix, alternate_prefix = recorded_prefix(PATH, 1), recorded_prefix(ALTERNATE, 1)
    assert first_prefix["current"][:64] == alternate_prefix["current"][:64]
    assert first_prefix["current"] != alternate_prefix["current"]
    assert proposal(plan, pin, empty(first_prefix["current"]))["reason"] == "unexpected_start"
    assert proposal(plan, pin, first_prefix | {"current": alternate_prefix["current"]})["reason"] == "unexpected_current"
    assert proposal(plan, pin, first_prefix | {"steps": alternate_prefix["steps"]})["reason"] == "unexpected_prefix"
    assert proposal(plan, pin, first_prefix)["proposal"]["action"] == CLICK
    assert proposal(plan, pin, alternate_prefix)["proposal"]["action"] == CLICK


def test_competing_path_never_uses_order_or_allows_prior_fork(root):
    first, pin, _ = bundle(root)
    choice, _, _ = bundle(root, CHOICE, transient=TRIAL_2)
    plan = compile_route_set(root, [choice, first], expected_scope_sha256=pin, goal=GOAL)
    for prefix in (empty(), recorded_prefix(PATH, 1), recorded_prefix(CHOICE, 1)):
        report = proposal(plan, pin, prefix)
        assert report["status"] == "abstained" and report["reason"] == "ambiguous_next_step"
        assert report["proposal"] is None


def test_selected_source_can_block_another_members_path(root):
    first, pin, _ = bundle(root)
    contradicts = record(root, [(A, ENTER, MISMATCH)])
    alternate, _, _ = bundle(root, ALTERNATE, transient=TRIAL_3, extra=[contradicts])
    plan = compile_route_set(root, [first, alternate], expected_scope_sha256=pin, goal=GOAL)
    assert proposal(plan, pin, empty())["reason"] == "contradictory_selected_recordings"
    assert proposal(plan, pin, recorded_prefix(PATH, 1))["reason"] == "contradictory_selected_recordings"
    assert proposal(plan, pin, empty(ALTERNATE_START))["status"] == "proposal"


def test_compile_rejects_bad_pin_scope_goal_and_budgets(root, monkeypatch):
    first, pin, _ = bundle(root)
    wrong_scope, _, _ = bundle(root, ALTERNATE, transient=TRIAL_3, capture_width=22)
    for bad in ([first, first], [(first[0], "0" * 64)], [first] * 5, [first, wrong_scope]):
        with pytest.raises(ValueError):
            compile_route_set(root, bad, expected_scope_sha256=pin, goal=GOAL)
    with pytest.raises(ValueError, match="different contextual goal"):
        compile_route_set(root, [first], expected_scope_sha256=pin, goal=START)
    with monkeypatch.context() as patch:
        patch.setattr(discovery_route_set, "MAX_TRACE_REFERENCES", 2)
        with pytest.raises(ValueError, match="recording reference"):
            compile_route_set(root, [first], expected_scope_sha256=pin, goal=GOAL)
    monkeypatch.setattr(discovery_route_set, "MAX_SOURCE_ACTIONS", 8)
    with pytest.raises(ValueError, match="recorded action limit"):
        compile_route_set(root, [first], expected_scope_sha256=pin, goal=GOAL)


def test_propose_refuses_noncanonical_unsafe_or_unpinned_artifact(root):
    first, pin, _ = bundle(root)
    plan = compile_route_set(root, [first], expected_scope_sha256=pin, goal=GOAL)
    with pytest.raises(ValueError, match="independent pin"):
        propose_route_step(plan.data, encode(empty()), expected_digest="0" * 64,
                           expected_scope_sha256=pin, goal=GOAL)
    with pytest.raises(ValueError):
        propose_route_step(plan.data, encode(empty()), expected_digest=plan.digest,
                           expected_scope_sha256="0" * 64, goal=GOAL)
    raw = json.loads(plan.data)
    raw["executable"] = True
    new = encode(raw)
    with pytest.raises(ValueError, match="format"):
        propose_route_step(new, encode(empty()), expected_digest=sha256(new).hexdigest(),
                           expected_scope_sha256=pin, goal=GOAL)
    raw["executable"] = False
    raw["routes"][0]["steps"][1]["action"] = {"kind": "tap", "key": "a"}
    new = encode(raw)
    with pytest.raises(ValueError):
        propose_route_step(new, encode(empty()), expected_digest=sha256(new).hexdigest(),
                           expected_scope_sha256=pin, goal=GOAL)


def test_public_cli_and_quiescent_profile_unchanged(root):
    first, pin, _ = bundle(root)
    holdout = record(root, PATH, transient=TRIAL_2)
    with closing(sqlite3.connect(root / "knowledge.sqlite3")) as db:
        raw = json.loads(_evidence(db, holdout))
    states = iter(":".join(parts) for parts in _contexts(raw))
    heldout_prefix = empty(next(states))
    before = next(states)
    for _ in raw["actions"][0]["frames"][1:]:
        after = next(states)
    heldout_prefix.update(current=after, steps=[
        dict(before=before, action=raw["actions"][0]["action"], expected_after=after)])
    member, artifact, prefix = [root / name for name in ("member.json", "route-set.json", "prefix.json")]
    member.write_bytes(first[0])
    profile_before = (root / "knowledge.sqlite3").read_bytes()
    base = [sys.executable, "-m", "cvplay.discovery_route_set"]
    common = ["--scope-sha256", pin, "--goal", GOAL]
    result = subprocess.run([*base, "compile", "--profile", str(root), "--member", str(member), first[1],
                             *common], capture_output=True, check=True)
    artifact.write_bytes(result.stdout)
    assert (root / "knowledge.sqlite3").read_bytes() == profile_before
    # Fresh process after relocating the original member file: the bounded
    # proposal is self-contained and still requires the separate caller pin.
    member.unlink()
    prefix.write_bytes(encode(heldout_prefix))
    command = [*base, "propose", "--route-set", str(artifact), "--route-set-sha256",
               sha256(result.stdout).hexdigest(), "--prefix", str(prefix), *common]
    no_socket = ("import runpy,sys\n"
                 "def audit(event,args):\n"
                 "    if event.startswith('socket.'): raise AssertionError('socket activity')\n"
                 "sys.addaudithook(audit)\nrunpy.run_module('cvplay.discovery_route_set',run_name='__main__')\n")
    checked = subprocess.run([sys.executable, "-c", no_socket, *command[3:]], capture_output=True, check=True)
    assert json.loads(checked.stdout)["proposal"]["action"] == CLICK
    prefix.write_bytes(b'{"start": 1, "start": 2}')
    refused = subprocess.run(command, capture_output=True)
    assert refused.returncode == 2 and not refused.stdout
    assert str(root).encode() not in refused.stderr
    assert (root / "knowledge.sqlite3").read_bytes() == profile_before
