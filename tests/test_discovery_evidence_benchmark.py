from contextlib import closing
from io import BytesIO
import json
import subprocess
import sys
import time
from types import SimpleNamespace

from PIL import Image, ImageDraw
import pytest

from cvplay.actions import ActionCapabilities
from cvplay.core import Action, Observation, Outcome
from cvplay.discovery_evidence_benchmark import collect
from cvplay.native_control_memory import ControlMemory, control_scope
from cvplay.storage import Profile, Recording
from cvplay.visual_exploration import VisualExplorer

BUILD = "a" * 40
CAPS = ActionCapabilities(("a", "w"))
FIRST_SUMMARY = {"a": [1, 0], "w": [2, 2]}
WINDOW = {"hwnd": "42", "tid": 9, "pid": 55}


def image(offset, *, subtle=False):
    pil = Image.new("RGB", (36, 24), color=(0, 0, 0))
    ImageDraw.Draw(pil).rectangle((offset, 1, offset+4, 17), fill=(240, 150, 100))
    if subtle:
        pil.putpixel((0, 0), (1, 0, 0))
    fn = BytesIO()
    pil.save(fn, format="PNG")
    return Observation(fn.getvalue(), 0)


def record(profile, arm, *, geometry=(100, 100, 500, 300), window=WINDOW,
           prior=FIRST_SUMMARY, warm_uses=True, build=BUILD, own=None, subtle=False,
           omit_effect=False, tamper_effect=False):
    rec = Recording(profile.root)
    warm = arm == "resumed"
    scope = control_scope(CAPS, None, "windows")
    rec.event("session_context", environment="windows", mode="explore", workflow="dashboard",
              network_authorized=False, target_window=window, remember_controls=True,
              build_revision=build)
    rec.event("control_observations_loaded", scope=json.loads(scope), matching_sessions=int(warm),
              profile_sessions=int(warm), observations=prior if warm else {},
              eligible_keys=["w"] if warm else [])
    rec.event("native_target", target_window=window)
    rec.event("configuration", mode="hybrid", session_mode="explore", action_capabilities=CAPS.describe(),
              exploration="adaptive-native-v3", scheduler="hybrid", objective=None, max_requests=0,
              max_actions=32, max_age_ms=500, seconds=3, settle_ms=150)
    observations = [image(offset) for offset in (3, 10, 20)]
    observations.append(image(20, subtle=True))
    images = [rec.frame(observation) for observation in observations]
    rec.event("initial_observation", frame=images[0], geometry=geometry)
    transitions = ([(0, "w", 1), (1, "w", 2)] if warm_uses else [(0, "a", 1)]) if warm else [
        (0, "a", 0), (0, "w", 1), (1, "w", 2), *(([(2, "w", 0)] if arm == "scratch" else []))]
    if subtle:
        transitions[-1] = (2, "w", 3)
    policy = VisualExplorer(CAPS, adaptive=True)
    policy.start()
    for step, (before, key, after) in enumerate(transitions):
        rec.event("action_request", step=step, before=images[before], key=key, source="exploration",
                  action={"kind": "tap", "key": key}, geometry=geometry)
        rec.event("action_result", step=step, after=images[after], geometry=geometry, reward=None)
        effect = policy.observe(observations[before], Action(key), observations[after])
        if tamper_effect and step == len(transitions)-1:
            effect["coarse_state_changed"] = not effect["coarse_state_changed"]
        if not (omit_effect and step == len(transitions)-1):
            rec.event("visual_effect", step=step, **effect)
    summary = own if own is not None else {
        key: list(counts) for key, counts in policy.control_summary().items()}
    rec.event("session_end", steps=len(transitions), stop="deadline", watchdog_stop=False,
              elapsed_seconds={"first": 1.2, "resumed": .6, "scratch": 1.4}[arm], http_requests=0,
              exploration=dict(policy="adaptive-native-v3", state_representation="native-pooled-v1",
                               stagnation_limit=4, actions=len(transitions),
                               prior_supported_taps=2 if warm and warm_uses else 0),
              control_observations=dict(commit_eligible=True, session_counts=summary))
    return rec.id, summary


def pack(tmp_path, *, first=None, resumed=None, scratch=None, scratch_receipt=True):
    fresh = Profile(tmp_path / "warm")
    cold = Profile(tmp_path / "cold")
    for profile in (fresh, cold):
        profile.bind_environment("windows")
    initial, summary = record(fresh, "first", **(first or {}))
    mem = ControlMemory(fresh, CAPS, None)
    assert mem.commit(initial, summary) == "committed"
    warm, summary = record(fresh, "resumed", **(resumed or {}))
    assert mem.commit(warm, summary) == "committed"
    scratch, summary = record(cold, "scratch", **(scratch or {}))
    if scratch_receipt:
        assert ControlMemory(cold, CAPS, None).commit(scratch, summary) == "committed"
    manifest = dict(schema_version=1, source="operator_capture", case="roguelike-184", id="move-1",
                    build=BUILD, backend="windows", goal_id="move-and-return", operator_restarted=True,
                    budget=dict(actions=8, repeated_probes=8, model_requests=0, elapsed_ms=3000),
                    trials={arm: dict(session=ident, outcome=outcome) for arm, ident, outcome in (
                        ("first", initial, "failure"), ("resumed", warm, "success"), ("scratch", scratch, "unknown"))})
    return manifest, fresh.root, cold.root


def test_collects_observed_costs_and_checks_used_prior_without_qualifying(tmp_path):
    manifest, warm, cold = pack(tmp_path)
    result = collect(manifest, warm, cold)
    assert result["comparison"]["cases"]["roguelike-184"]["first_vs_resumed"]["outcome_pairs"]["failure"]["success"] == 1
    assert result["comparison"]["cases"]["roguelike-184"]["scratch_vs_resumed"]["total_change"]["actions"] == -2
    assert result["reference_probe_repeats"] == {"resumed": 2, "scratch": 3}
    assert result["resumed_minus_scratch_reference_probes"] == -1
    costs = result["report"]["pairs"][0]["trials"]["resumed"]["cost"]
    assert costs == dict(actions=2, repeated_probes=0, model_requests=0, elapsed_ms=600)
    assert result["opening_choice_changed_with_prior"] and result["prior_supported_taps"] == 2
    assert not result["restart_verified"] and not result["physical_delivery_verified"] and not result["native_qualified"]
    for root in (warm, cold):
        with closing(Profile(root).connect()) as db:
            assert db.execute("SELECT COUNT(*) FROM sqlite_master WHERE name='discovery_recordings_v1'").fetchone() == (0,)


@pytest.mark.parametrize("changes,match", [
    ({"geometry": (100, 100, 550, 300)}, "Pair scope changed"),
    ({"geometry": (200, 200, 600, 400)}, "Pair scope changed"),
    ({"window": {"hwnd": "43", "tid": 9, "pid": 55}}, "Pair scope changed"),
    ({"build": "b" * 40}, "exact-build"),
    ({"warm_uses": False}, "load and use"),
    ({"prior": {"a": [2, 0], "w": [3, 3]}}, "load and use"),
])
def test_refuses_unmatched_scope_and_unproven_prior(tmp_path, changes, match):
    manifest, warm, cold = pack(tmp_path, resumed=changes)
    with pytest.raises(ValueError, match=match):
        collect(manifest, warm, cold)


def test_refuses_fixture_missing_preconditions_and_shared_scratch(tmp_path):
    manifest, warm, cold = pack(tmp_path)
    with pytest.raises(ValueError, match="operator-provided"):
        collect(dict(manifest, source="fixture"), warm, cold)
    with pytest.raises(ValueError, match="restart"):
        collect(dict(manifest, operator_restarted=False), warm, cold)
    with pytest.raises(ValueError, match="independent profile"):
        collect(manifest, warm, warm)
    manifest["trials"]["scratch"]["outcome"] = "not_run"
    with pytest.raises(ValueError, match="distinct completed"):
        collect(manifest, warm, cold)


def test_first_terminal_log_is_not_a_substitute_for_commit(tmp_path):
    manifest, warm, cold = pack(tmp_path)
    with closing(Profile(warm).connect()) as db, db:
        db.execute("DELETE FROM native_control_observations")
    with pytest.raises(ValueError, match="stored native control"):
        collect(manifest, warm, cold)


def test_collect_cli_reads_three_validated_recordings(tmp_path):
    manifest, warm, cold = pack(tmp_path)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    use = [sys.executable, "-m", "cvplay.discovery_evidence_benchmark", "--manifest", str(path),
           "--warm-profile", str(warm), "--scratch-profile", str(cold)]
    result = json.loads(subprocess.check_output(use, text=True))
    assert result["comparison"]["cases"]["marble-age-183"]["status"] == "not_run"
    assert result["prior_supported_taps"] == 2 and not result["native_qualified"]


def test_refuses_scratch_with_cross_profile_receipt(tmp_path):
    manifest, warm, cold = pack(tmp_path)
    assert ControlMemory(Profile(cold), CAPS, None).commit(manifest["trials"]["first"]["session"],
                                                         FIRST_SUMMARY) == "committed"
    with pytest.raises(ValueError, match="contain each other's trial"):
        collect(manifest, warm, cold)


def test_copied_scratch_trace_without_own_completion_receipt_is_not_comparable(tmp_path):
    # The validated trace and separate empty database are exactly what a
    # directory-only copy could provide. Neither substitutes for its row.
    manifest, warm, cold = pack(tmp_path, scratch_receipt=False)
    with pytest.raises(ValueError, match="Scratch trial lacks matching stored native control evidence"):
        collect(manifest, warm, cold)


def test_refuses_scratch_profile_with_an_unrelated_receipt(tmp_path):
    manifest, warm, cold = pack(tmp_path)
    assert ControlMemory(Profile(cold), CAPS, None).commit("b" * 32, FIRST_SUMMARY) == "committed"
    with pytest.raises(ValueError, match="Unexpected native control receipts"):
        collect(manifest, warm, cold)


@pytest.mark.parametrize("forged", [
    {"a": [1, 0], "w": [3, 2]},
    {"a": [1, 1], "w": [2, 2]},
])
def test_matching_forged_first_terminal_and_receipt_counts_are_not_proof(tmp_path, forged):
    manifest, warm, cold = pack(tmp_path, first={"own": forged}, resumed={"prior": forged})
    with pytest.raises(ValueError, match="First per-key control counts disagree with paired captures"):
        collect(manifest, warm, cold)


def test_pooled_observed_effect_not_png_digest_controls_changed_count(tmp_path):
    # Scratch's last tap changes a pixel below the pooled policy threshold.
    manifest, warm, cold = pack(tmp_path, scratch={"subtle": True})
    assert collect(manifest, warm, cold)["prior_supported_taps"] == 2
    manifest, warm, cold = pack(tmp_path / "forged", scratch={
        "subtle": True, "own": {"a": [1, 0], "w": [3, 3]}})
    with pytest.raises(ValueError, match="Scratch per-key control counts disagree with paired captures"):
        collect(manifest, warm, cold)


@pytest.mark.parametrize("change,match", [
    ({"omit_effect": True}, "Missing or misplaced paired native visual effect"),
    ({"tamper_effect": True}, "visual effect disagrees with paired captures"),
])
def test_refuses_legacy_or_forged_effects(tmp_path, change, match):
    manifest, warm, cold = pack(tmp_path, first=change)
    with pytest.raises(ValueError, match=match):
        collect(manifest, warm, cold)


def test_reads_actual_worker_recordings_and_ledger(tmp_path, monkeypatch):
    # Exercise the writer, scheduler and reader contract without sending any
    # native input. The scratch fixture's own observations differ only after
    # input, so separate histories remain distinct even at coarse log timestamps.
    from cvplay import native_hybrid, storage, windows
    from test_native_hybrid import Monitor

    monkeypatch.setattr(storage, "time", SimpleNamespace(time=time.time, monotonic=lambda: 0.0))
    movement_per_press = 7

    class ScriptedGame:
        def __init__(self, _hwnd, keys, *, extended, buttons, expected_identity, **_):
            self._window_identity = expected_identity
            self.allowed_keys = keys
            self.action_capabilities = ActionCapabilities(keys, extended, buttons)
            self.offset = 3

        def observe(self):
            return Observation(image(self.offset).png, time.monotonic(), (100, 100, 500, 300))

        def act(self, action):
            if action == Action("w"):
                self.offset += movement_per_press
            return Outcome()

        def close(self):
            pass

    monkeypatch.setattr(native_hybrid, "supported", lambda: True)
    monkeypatch.setattr(native_hybrid, "Watchdog", Monitor)
    monkeypatch.setattr(windows, "WindowsGame", ScriptedGame)
    monkeypatch.setenv("CV_PLAY_BUILD_REVISION", BUILD)
    warm, cold = (Profile(tmp_path / name) for name in ("warm", "scratch"))

    def run(profile):
        return native_hybrid.run_native_hybrid(profile, 42, CAPS, (), goal="visible movement",
                    authorize=True, expected_identity=(9, 55), workflow="dashboard", session_mode="explore",
                    remember_controls=True, local_policy=VisualExplorer(CAPS, adaptive=True),
                    seconds=3, interval_ms=10, max_requests=0, max_actions=3)

    first, resumed = run(warm), run(warm)
    movement_per_press = 9
    runs = [first, resumed, run(cold)]
    assert all(r["control_observations"]["persistence"] == "committed" for r in runs)
    manifest = dict(schema_version=1, source="operator_capture", case="roguelike-184", id="worker-contract",
                    build=BUILD, backend="windows", goal_id="move", operator_restarted=True,
                    budget=dict(actions=3, repeated_probes=3, model_requests=0, elapsed_ms=3000),
                    trials={name: dict(session=r["session"], outcome="unknown")
                            for name, r in zip(("first", "resumed", "scratch"), runs, strict=True)})
    report = collect(manifest, warm.root, cold.root)
    assert report["opening_choice_changed_with_prior"] and report["prior_supported_taps"] == 3
    assert not report["native_qualified"]
