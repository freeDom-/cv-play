"""Measure the scoped visual control-memory preference on a disposable fixture."""
from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from threading import get_ident
from time import monotonic

from PIL import Image, ImageDraw

from .actions import ActionCapabilities
from .core import MAX_FRAME_BYTES, Action, Observation, Outcome
from .hybrid import DispatchInterrupted, run_hybrid
from .native_control_memory import ControlMemory
from .storage import Profile, Recording, canonical
from .visual_exploration import VisualExplorer

_CAPS = ActionCapabilities(("a", "w"))
_LIMITS = {"seconds": 4, "interval_ms": 10, "max_age_ms": 500, "max_actions": 12, "max_requests": 0}
# This is only the existing ledger schema key inside disposable profiles.
_LEDGER_ENVIRONMENT = "linux-x11"
_GOAL = (9, 190, 84)
_LAYOUTS = (("left", 0), ("shifted", 9))
_COMPLETE = "visual stagnation after scoped taps"


def _frame(stage, shift):
    image = Image.new("RGB", (320, 240), "#203040")
    paint = ImageDraw.Draw(image)
    x = 20 + 45 * stage + shift
    paint.rectangle((x, 90, x + 30, 125), fill="white")
    if stage == 3:
        paint.rectangle((240, 45, 300, 85), fill=_GOAL)
    return Observation.from_image(image)


class _ProbeGame:
    allowed_keys = _CAPS.keys

    def __init__(self, productive, shift):
        self._productive = productive
        self._screens = tuple(_frame(stage, shift) for stage in range(4))
        self._stage = 0
        self._owner = get_ident()
        self.delivered = []
        self.closed = False

    def observe(self):
        if self.closed or get_ident() != self._owner:
            raise RuntimeError("Fixture observation outside its owner thread")
        return replace(self._screens[self._stage], captured_at=monotonic())

    def act(self, action):
        if self.closed or get_ident() != self._owner or type(action) is not Action:
            raise RuntimeError("Fixture dispatch outside its owner thread")
        _CAPS.authorize(action)
        self.delivered.append(action.key)
        if action.key == self._productive:
            self._stage = min(self._stage + 1, 3)
        # Native exploration does not receive fixture goal/score information.
        return Outcome()

    def close(self):
        self.closed = True


def _unexpected_reasoning(*_):
    raise RuntimeError("Fixture must never use a reasoner")


def _visible_goal(observation):
    """Check the rendered marker on a recorded frame, never fixture state."""
    points = ((.77, .21), (.90, .21), (.77, .33), (.90, .33), (.84, .275))
    return observation.pixels(points) == (_GOAL,) * len(points)


def _observe_recorded(recording, name):
    # Read only files produced by this fixture; check their byte identity too.
    if type(name) is not str or len(name) != 68 or not name.endswith(".png"):
        raise ValueError("Invalid fixture frame reference")
    digest = name[:-4]
    if any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid fixture frame reference")
    with (recording.path / name).open("rb") as stream:
        png = stream.read(MAX_FRAME_BYTES + 1)
    if not 0 < len(png) <= MAX_FRAME_BYTES or sha256(png).hexdigest() != digest:
        raise ValueError("Fixture frame identity changed")
    return Observation(png, 0)


def _summarize(recording, game, report, dispatch_refusal):
    events = [json.loads(line) for line in (recording.path / "events.jsonl").read_text(
        encoding="utf-8").splitlines()]
    initial, = (row["frame"] for row in events if row["event"] == "initial_observation")
    if _visible_goal(_observe_recorded(recording, initial)):
        raise ValueError("Fixture starts at the goal")
    asks = [row for row in events if row["event"] == "action_request"]
    effects = [row for row in events if row["event"] == "action_result"]
    skipped = [row for row in events if row["event"] == "action_skipped"]
    if dispatch_refusal is not None:
        if (len(skipped) != 1 or len(asks) != len(effects) + 1 or
                skipped[0]["step"] != asks[-1]["step"] or skipped[0]["step"] != len(effects) or
                skipped[0]["dispatch_refusal"] != dispatch_refusal or
                asks[-1]["before"] != (effects[-1]["after"] if effects else initial)):
            raise ValueError("Invalid fixture dispatch refusal recording")
        asks.pop()
    elif skipped:
        raise ValueError("Unexpected fixture dispatch refusal")
    if (len(asks) != len(effects) or len(asks) != report["actions"] or
            [row["action"]["key"] for row in asks] != game.delivered or
            not game.closed or report["reasoning_requests"] or report["reward"] is not None or
            report["terminal"] or report["promotion"]):
        raise ValueError("Fixture trace does not match delivered actions")

    prefix, goal_elapsed = [], None
    previous = initial
    all_pairs = []
    for step, (ask, effect) in enumerate(zip(asks, effects, strict=True)):
        if (ask["step"] != step or effect["step"] != step or ask["source"] != "exploration" or
                ask["action"] != {"kind": "tap", "key": ask["key"]} or ask["before"] != previous or
                effect["reward"] is not None or effect["terminal"]):
            raise ValueError("Fixture observation/action pairing changed")
        pair = (ask["before"], ask["key"], ask["before"] == effect["after"])
        all_pairs.append(pair[:2])
        previous = effect["after"]
        if goal_elapsed is None:
            prefix.append(pair)
            if _visible_goal(_observe_recorded(recording, previous)):
                goal_elapsed = effect["elapsed"]

    run_complete = dispatch_refusal is None and report["stop"] == _COMPLETE
    counts = dict(outcome="success" if goal_elapsed is not None else "failure" if run_complete else "unknown",
                  run_complete=run_complete, dispatch_refusal=dispatch_refusal, refused_actions=len(skipped),
                  actions_to_goal=len(prefix) if goal_elapsed is not None else None,
                  goal_recording_ms=round(goal_elapsed * 1000) if goal_elapsed is not None else None,
                  actions_total=report["actions"], scheduler_elapsed_ms=round(report["elapsed_seconds"] * 1000),
                  within_run_exact_repeats=len(all_pairs) - len(set(all_pairs)),
                  model_requests=report["reasoning_requests"], stop=report["stop"],
                  first_action=game.delivered[0] if game.delivered else None)
    return initial, tuple(prefix) if goal_elapsed is not None else None, counts


def _receipt(profile, ledger, session=None):
    """Fingerprint an actual row in a disposable profile, never a policy estimate."""
    with closing(profile.connect()) as db:
        present = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_control_observations'").fetchone()
        if not present:
            return None
        sql = "SELECT session, summary FROM native_control_observations WHERE scope=?"
        rows = (db.execute(sql + " LIMIT 2", (ledger.scope,)).fetchall() if session is None else
                db.execute(sql + " AND session=?", (ledger.scope, session)).fetchall())
    if len(rows) != 1:
        return None
    ident, summary = rows[0]
    return dict(session=ident, sha256=sha256(canonical([ledger.scope, ident, summary]).encode()).hexdigest())


def _arm(root, productive, shift, use_memory):
    # Recreate Profile, ledger, policy, fixture, and recording on every arm.
    profile = Profile(root)
    ledger = ControlMemory(profile, _CAPS, None, environment=_LEDGER_ENVIRONMENT)
    before = ledger.inspect()
    prior = _receipt(profile, ledger)
    policy = VisualExplorer(_CAPS, adaptive=True)
    if use_memory:
        policy.set_control_hints(before["observations"])
    applied = before["matching_sessions"] if policy.control_hints else 0
    game = _ProbeGame(productive, shift)
    recording = Recording(root, max_bytes=2 * 1024 * 1024, terminal_reserve=4096)
    refusal = None
    start = monotonic()
    try:
        report = run_hybrid(game, (), _unexpected_reasoning, expected_capabilities=_CAPS,
                            recording=recording, local_policy=policy, session_mode="explore", **_LIMITS)
    except DispatchInterrupted as exc:
        # Keep the verified prefix after a refused request, without claiming
        # that the request was delivered or that a receipt can be committed.
        refusal = exc.reason
        progress = exc._cvplay_live_progress
        report = dict(actions=progress["actions"], reasoning_requests=progress["reasoning_requests"],
                      reward=None, terminal=False, promotion=False,
                      stop="dispatch refused", elapsed_seconds=monotonic() - start)
        recording.event("session_error", steps=report["actions"], stop=report["stop"], dispatch_refusal=refusal)
    else:
        recording.event("session_end", steps=report["actions"], stop=report["stop"])
    initial, prefix, counts = _summarize(recording, game, report, refusal)
    committed = None
    if use_memory and counts["run_complete"]:
        summary = policy.control_summary()
        if ledger.commit(recording.id, summary) != "committed" or ledger.commit(recording.id, summary) != "already_committed":
            raise ValueError("Fixture ledger completion is not idempotent")
        committed = _receipt(profile, ledger, recording.id)
        if committed is None:
            raise ValueError("Fixture ledger receipt could not be verified")
    elif not use_memory and (ledger.inspect() != before or _receipt(profile, ledger) != prior):
        raise ValueError("Memory opt-out changed the fixture ledger")
    return initial, prefix, dict(counts, memory_enabled=use_memory, matching_prior_sessions=before["matching_sessions"],
                                 applied_prior_sessions=applied, prior_supported_taps=policy.prior_supported_taps,
                                 available_prior_hint_keys=before["eligible_keys"], applied_prior_hint_keys=sorted(policy.control_hints),
                                 prior_control_receipt=prior, committed_control_receipt=committed)


def _repeats(first, arm):
    """Count prior exact state/tap pairs and subset with repeatably zero change."""
    if first is None or arm is None:
        return None, None
    pairs = {entry[:2] for entry in first}
    unchanged = {entry[:2] for entry in first if entry[2]}
    return (sum(entry[:2] in pairs for entry in arm),
            sum(entry[:2] in unchanged and entry[2] for entry in arm))


def _trial(root, label, layout, shift, productive, order):
    first_start, reference, first = _arm(root / label / "warm", productive, shift, True)
    reports = {"first": dict(first, expected_prior_sessions=0)}
    frozen_first = first["committed_control_receipt"]
    invalid = []
    if not first["run_complete"]:
        invalid.append("first_censored")
    if first["outcome"] != "success":
        invalid.append("first_goal_unverified")
    if first["matching_prior_sessions"] != 0:
        invalid.append("first_prior_not_empty")
    if frozen_first is None:
        invalid.append("first_receipt_missing")

    for arm in order:
        scratch = arm == "scratch"
        start, prefix, report = _arm(root / label / ("scratch" if scratch else "warm"),
                                     productive, shift, arm != "opt_out")
        if start != first_start:
            raise ValueError("Fixture arms do not begin with the same screenshot")
        expected_prior = 0 if scratch else 1
        if not report["run_complete"]:
            invalid.append(f"{arm}_censored")
        if report["outcome"] != "success":
            invalid.append(f"{arm}_goal_unverified")
        if (report["matching_prior_sessions"] != expected_prior or
                report["prior_control_receipt"] != (None if scratch else frozen_first)):
            invalid.append(f"{arm}_prior_receipt_unmatched")
        if report["applied_prior_sessions"] != int(arm == "memory_reopened"):
            invalid.append(f"{arm}_applied_prior_unmatched")
        if arm == "memory_reopened" and not report["prior_supported_taps"]:
            invalid.append("memory_reopened_no_prior_supported_actions")
        if arm != "opt_out" and report["committed_control_receipt"] is None:
            invalid.append(f"{arm}_receipt_missing")
        repeated, unproductive = _repeats(reference, prefix)
        reports[arm] = dict(report, expected_prior_sessions=expected_prior,
                            first_arm_exact_repeats=repeated, first_arm_no_effect_repeats=unproductive)
    return dict(id=label, layout=layout, productive_binding=productive, arm_order=["first", *order], arms=reports,
                treatment_valid=not invalid, invalid_treatment_reasons=invalid)


def _contrast(cases, metric):
    pairs = [(case["arms"]["scratch"][metric], case["arms"]["memory_reopened"][metric]) for case in cases
             if case["treatment_valid"]]
    observed = [(baseline, memory) for baseline, memory in pairs if baseline is not None and memory is not None]
    baseline = sum(left for left, _ in observed)
    memory = sum(right for _, right in observed)
    return dict(paired_successes=len(observed), invalid_treatment_pairs=len(cases) - len(pairs),
                zero_baseline_pairs=sum(left == 0 for left, _ in observed),
                scratch=baseline if observed else None, memory_reopened=memory if observed else None,
                reduction_percent=round(100 * (baseline - memory) / baseline, 2) if baseline else None)


def measure_fixture():
    """Run fixed counterbalanced scenarios, without user profile or OS input."""
    with tempfile.TemporaryDirectory(prefix="cv-play-control-memory-") as directory:
        root = Path(directory)
        cases = []
        for layout_index, (layout, shift) in enumerate(_LAYOUTS):
            for key_index, productive in enumerate(_CAPS.keys):
                paired = (("scratch", "memory_reopened") if (layout_index + key_index) % 2 else
                          ("memory_reopened", "scratch"))
                # Opt-out sees the very same single first-arm ledger as the
                # later memory-enabled arm; it must not alter that ledger.
                cases.append(_trial(root, f"{layout}-{productive}", layout, shift, productive, ("opt_out", *paired)))
    contrast = {metric: _contrast(cases, metric) for metric in
                ("first_arm_no_effect_repeats", "first_arm_exact_repeats", "actions_to_goal")}
    # This status describes a fully observed benchmark, not a threshold or release gate.
    complete = all(case["treatment_valid"] and all(arm["outcome"] == "success" for arm in case["arms"].values())
                   for case in cases)
    return dict(schema_version=1, source="built_in_offline_control_memory_fixture", complete=complete,
                limits=_LIMITS.copy(), capabilities=_CAPS.describe(), cases=cases, contrast=contrast,
                checkpoint_resume_verified=False, process_restart_verified=False,
                native_delivery_verified=False, native_qualified=False, promotion=False)
