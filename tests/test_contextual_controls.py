from dataclasses import replace

import pytest

from cvplay.actions import ActionCapabilities, ExtendedAction
from cvplay.contextual_controls import ControlContext, ContextualControlMemory, ControlTrial
from cvplay.core import Action
from cvplay.storage import Profile


CAPS = ActionCapabilities(("enter",), ("hold", "click", "drag"), ("left",))
AFTER = "c" * 64
BEFORE = ControlContext("a" * 64, "b" * 64)
OFFSETS = (100, 200)


def ledger(root, **kwargs):
    return ContextualControlMemory(Profile(root), CAPS, kwargs.pop("region", None),
                                   game=kwargs.pop("game", "test-game"),
                                   capture_size=kwargs.pop("capture_size", (1920, 1080)),
                                   encoder=kwargs.pop("encoder", "test-encoder-v1"), **kwargs)


def trial(action, target=AFTER):
    return ControlTrial(BEFORE, action, OFFSETS, (target, target))


def record(memory, n, *trials):
    return memory.commit(f"{n:064x}", trials)


@pytest.mark.parametrize("action", [
    Action("enter"),
    ExtendedAction.parse({"kind": "hold", "keys": ["enter"], "duration_ms": 100}),
    ExtendedAction.parse({"kind": "click", "button": "left", "point": [0.2, 0.4]}),
    ExtendedAction.parse({"kind": "drag", "button": "left", "point": [0.2, 0.4],
                          "end": [0.8, 0.4], "duration_ms": 200}),
])
def test_mixed_actions_persist_without_authority(tmp_path, action):
    memory = ledger(tmp_path)
    for n in (1, 2):
        assert record(memory, n, trial(action), trial(None, BEFORE.frame)) == "committed"
    report = ledger(tmp_path).inspect(BEFORE, action, OFFSETS)
    assert report["status"] == "observed_difference" and report["observed_after"] == AFTER
    assert report["active_recordings"] == report["baseline_recordings"] == 2
    assert not any(report[k] for k in ("promotion", "causal", "reward_inferred", "dispatch_authority"))


def test_repeats_come_from_distinct_sources(tmp_path):
    memory = ledger(tmp_path)
    action = Action("enter")
    active = trial(action)
    passive = trial(None, BEFORE.frame)
    assert record(memory, 1, active, active, passive, passive) == "committed"
    assert record(ledger(tmp_path), 1, active, active, passive, passive) == "already_committed"
    assert memory.inspect(BEFORE, action, OFFSETS)["active_recordings"] == 1
    assert memory.inspect(BEFORE, action, OFFSETS)["status"] == "insufficient_repeats"
    with pytest.raises(ValueError, match="different contextual"):
        record(memory, 1, active, active, passive, active)


@pytest.mark.parametrize("active,passive,status", [
    ((AFTER, AFTER), (BEFORE.frame, AFTER), "passive_change"),
    ((AFTER, AFTER), (AFTER, AFTER), "passive_change"),
    ((AFTER, BEFORE.frame), (BEFORE.frame, BEFORE.frame), "conflicting_observations"),
    ((AFTER, None), (BEFORE.frame, BEFORE.frame), "unknown_observation"),
    ((BEFORE.frame, BEFORE.frame), (BEFORE.frame, BEFORE.frame), "no_observed_change"),
])
def test_animation_unknown_and_negative_evidence_abstain(tmp_path, active, passive, status):
    memory = ledger(tmp_path)
    action = Action("enter")
    for n in (1, 2):
        record(memory, n, replace(trial(action), samples=active),
               replace(trial(None), samples=passive))
    result = memory.inspect(BEFORE, action, OFFSETS)
    assert result["status"] == status and result["observed_after"] is None


def test_scope_and_history_aliases_or_schedule_never_combine(tmp_path):
    memory = ledger(tmp_path)
    action = Action("enter")
    for n in (1, 2):
        record(memory, n, trial(action), trial(None, BEFORE.frame))
    assert memory.inspect(None, action, OFFSETS)["status"] == "unknown_context"
    assert memory.inspect(replace(BEFORE, history=AFTER), action, OFFSETS)["status"] == "insufficient_repeats"
    assert memory.inspect(BEFORE, action, (200, 400))["status"] == "insufficient_repeats"
    assert ledger(tmp_path, game="other").inspect(BEFORE, action, OFFSETS)["status"] == "insufficient_repeats"
    assert ledger(tmp_path, region=(0, 0, .5, .5)).inspect(BEFORE, action, OFFSETS)["status"] == "insufficient_repeats"
    assert ledger(tmp_path, capture_size=(1280, 720)).inspect(BEFORE, action, OFFSETS)["status"] == "insufficient_repeats"
    assert ledger(tmp_path, encoder="test-encoder-v2").inspect(BEFORE, action, OFFSETS)["status"] == "insufficient_repeats"


def test_binding_profile_rejects_stale_ledger_for_read_and_write(tmp_path):
    memory = ledger(tmp_path)
    action = Action("enter")
    for n in (1, 2):
        record(memory, n, trial(action), trial(None, BEFORE.frame))
    assert memory.inspect(BEFORE, action, OFFSETS)["status"] == "observed_difference"

    # Committing descriptive evidence did not implicitly bind an unused profile.
    Profile(tmp_path).bind_environment("linux-x11")
    with pytest.raises(ValueError, match="different environment"):
        memory.inspect(BEFORE, action, OFFSETS)
    with pytest.raises(ValueError, match="different environment"):
        record(memory, 3, trial(action))
    # No leaked observations, and a rejected write did not consume this identity.
    compatible = ledger(tmp_path, environment="linux-x11")
    assert compatible.inspect(BEFORE, action, OFFSETS)["status"] == "insufficient_repeats"
    assert record(compatible, 3, trial(action)) == "committed"


@pytest.mark.parametrize("capture_size,encoder", [
    (None, "v1"), ((True, 1080), "v1"), ((1920, 0), "v1"), ((1920, 1080), ""),
])
def test_requires_native_dimensions_and_encoder(tmp_path, capture_size, encoder):
    with pytest.raises(ValueError):
        ledger(tmp_path, capture_size=capture_size, encoder=encoder)


def test_reject_unauthorized_batch_before_any_write(tmp_path):
    memory = ledger(tmp_path)
    action = Action("enter")
    with pytest.raises(ValueError, match="allowlist"):
        record(memory, 1, trial(action), trial(Action("f12")))
    assert memory.inspect(BEFORE, action, OFFSETS)["active_recordings"] == 0


def test_quotas_and_distinct_outcomes(tmp_path, monkeypatch):
    memory = ledger(tmp_path)
    action = Action("enter")
    for n, result in ((1, AFTER), (2, "d" * 64)):
        record(memory, n, trial(action, result), trial(None, BEFORE.frame))
    assert memory.inspect(BEFORE, action, OFFSETS)["status"] == "conflicting_observations"
    monkeypatch.setattr("cvplay.contextual_controls.MAX_RECORDINGS", 2)
    assert record(memory, 3, trial(action)) == "capacity"
    monkeypatch.setattr("cvplay.contextual_controls.MAX_QUERY_TRIALS", 1)
    assert memory.inspect(BEFORE, action, OFFSETS)["status"] == "comparison_budget"
