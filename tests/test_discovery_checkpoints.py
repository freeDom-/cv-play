from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from cvplay.discovery_checkpoints import CheckpointConflict, DiscoveryCheckpoints
from cvplay.storage import Profile

SCOPE = "1" * 64
LIMITS = dict(actions=3, model_calls=1, wall_ms=2_000, retries=1)
REF = "2" * 32


def test_reopen_resume_retains_distinct_evidence_progress_and_budget(tmp_path):
    store = DiscoveryCheckpoints(Profile(tmp_path))
    initial = store.create("train", SCOPE, LIMITS)
    job = initial["job"]
    paid = store.reserve(job, 0, {"actions": 2, "model_calls": 1, "wall_ms": 700})
    progress = dict(paid["progress"], screens_discovered=3, screens_verified=2, screens_unknown=1)
    paused = store.checkpoint(job, 1, progress=progress, evidence=[REF], pause=True)
    reopened = DiscoveryCheckpoints(Profile(tmp_path))
    assert reopened.resume_snapshot(job, mode="train", scope=SCOPE) == paused
    assert paused["requires_fresh_authorization"] is True
    assert paused["status"] == "paused"
    with pytest.raises(ValueError, match="mode or scope changed"):
        reopened.resume_snapshot(job, mode="evaluate", scope=SCOPE)
    with pytest.raises(ValueError, match="mode or scope changed"):
        reopened.resume_snapshot(job, mode="train", scope="3" * 64)
    with pytest.raises(ValueError, match="Invalid discovery counters"):
        reopened.reserve(job, 2, {"model_calls": 1})
    assert reopened.get(job) == paused
    resumed = reopened.reserve(job, 2, {"actions": 1})
    assert resumed["status"] == "open" and resumed["used"]["actions"] == 3
    saved = reopened.checkpoint(job, 3, progress=dict(progress, screens_unknown=0),
                                evidence=[REF, "4" * 32])
    assert saved["evidence"] == [REF, "4" * 32]
    assert saved["used"]["wall_ms"] == 700
    assert saved["progress"]["screens_unknown"] == 0


def test_concurrent_reservations_compete_for_one_revision(tmp_path):
    profile = Profile(tmp_path)
    job = DiscoveryCheckpoints(profile).create("evaluate", SCOPE, LIMITS)["job"]

    def task():
        try:
            return DiscoveryCheckpoints(profile).reserve(job, 0, {"actions": 1})["revision"]
        except CheckpointConflict:
            return None

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: task(), range(2)))
    assert results.count(1) == results.count(None) == 1
    assert DiscoveryCheckpoints(profile).get(job)["used"]["actions"] == 1


@pytest.mark.parametrize("status", ["completed", "cancelled", "failed"])
def test_terminal_state_cannot_resume_or_spend(tmp_path, status):
    store = DiscoveryCheckpoints(Profile(tmp_path))
    job = store.create("play", SCOPE, dict(LIMITS, model_calls=0))["job"]
    finished = store.finish(job, 0, status)
    assert finished["status"] == status
    with pytest.raises(ValueError, match="terminal"):
        store.resume_snapshot(job, mode="play", scope=SCOPE)
    with pytest.raises(ValueError, match="terminal"):
        store.reserve(job, 1, {"actions": 1})


def test_invalid_data_and_outdated_updates_do_not_change_checkpoint(tmp_path):
    store = DiscoveryCheckpoints(Profile(tmp_path))
    with pytest.raises(ValueError, match="mode"):
        store.create("other", SCOPE, LIMITS)
    with pytest.raises(ValueError, match="model-free"):
        store.create("play", SCOPE, LIMITS)
    with pytest.raises(ValueError, match="scope"):
        store.create("train", "scope", LIMITS)
    with pytest.raises(ValueError, match="Invalid discovery counters"):
        store.create("train", SCOPE, dict(LIMITS, actions=True))
    row = store.create("train", SCOPE, LIMITS)
    job = row["job"]
    with pytest.raises(ValueError, match="Verified count"):
        store.checkpoint(job, 0, progress=dict(row["progress"], controls_verified=1))
    with pytest.raises(ValueError, match="Duplicate discovery evidence"):
        store.checkpoint(job, 0, progress=row["progress"], evidence=[REF, REF])
    saved = store.checkpoint(job, 0, progress=dict(row["progress"], controls_discovered=1))
    with pytest.raises(CheckpointConflict):
        store.finish(job, 0, "completed")
    with pytest.raises(ValueError, match="backwards"):
        store.checkpoint(job, 1, progress=row["progress"])
    assert store.get(job) == saved


def test_cap_enforced_and_job_not_visible_in_other_profile(tmp_path, monkeypatch):
    first = DiscoveryCheckpoints(Profile(tmp_path / "first"))
    other_profile = Profile(tmp_path / "second")
    other = DiscoveryCheckpoints(other_profile)
    monkeypatch.setattr("cvplay.discovery_checkpoints._MAX_JOBS", 1)
    snapshot = first.create("train", SCOPE, LIMITS)
    with pytest.raises(ValueError, match="capacity reached"):
        first.create("train", SCOPE, LIMITS)
    with pytest.raises(KeyError):
        other.get(snapshot["job"])
    with closing(other_profile.connect()) as db:
        assert not db.execute("SELECT name FROM sqlite_master WHERE name='discovery_checkpoints_v1'").fetchall()
    assert first.get(snapshot["job"]) == snapshot
