import json
import pytest

from cvplay.algorithms import create_algorithm
from cvplay.demo import DemoGame
from cvplay.engine import run_episode
from cvplay.replay import ReplayStore
from cvplay.storage import Profile


def episode(profile, *, learn=True, mode="train", seed=1):
    env = DemoGame()
    env.reset(seed)
    return run_episode(env, profile, create_algorithm("key-v1"), "Explore",
                       learn=learn, mode=mode, max_steps=8, refresh_unchanged=True)


def test_replay_roundtrip_and_evaluation_exclusion(tmp_path):
    profile = Profile(tmp_path)
    profile.bind_environment("stages")
    training = episode(profile)
    store = ReplayStore(profile)
    assert store.ingest(training.session)
    assert not store.ingest(training.session)
    assert store.status()["transitions"] == training.steps
    samples = store.sample(8, 77)
    assert samples
    assert samples == ReplayStore(Profile(tmp_path)).sample(8, 77)
    assert all(t.session == training.session and t.reward_source == "native" and t.reward is not None for t in samples)
    assert all(t.before.startswith(bytes.fromhex("89504e47")) and t.after.startswith(bytes.fromhex("89504e47")) for t in samples)
    evaluation = episode(profile, learn=False, mode="evaluate")
    with pytest.raises(ValueError):
        store.ingest(evaluation.session)
    assert store.status()["episodes"] == 1


def test_replay_integrity_and_atomic_eviction(tmp_path, monkeypatch):
    from cvplay import replay
    profile = Profile(tmp_path)
    profile.bind_environment("stages")
    first = episode(profile)
    second = episode(profile, seed=2)
    store = ReplayStore(profile)
    assert store.ingest(first.session)
    monkeypatch.setattr(replay, "MAX_TRANSITIONS", max(first.steps, second.steps))
    assert store.ingest(second.session)
    assert store.status()["episodes"] == 1
    assert {t.session for t in store.sample(32, 0)} == {second.session}
    third = episode(profile, seed=3)
    path = profile.root / "sessions" / third.session
    events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
    frame = next(e["before"] for e in events if e["event"] == "action_request")
    (path / frame).write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        store.ingest(third.session)
    assert store.status()["episodes"] == 1
    with pytest.raises(ValueError):
        store.ingest("../bad")
    with pytest.raises(ValueError):
        store.sample(True, 0)


def test_replay_rejects_incomplete_and_corrupt_storage(tmp_path):
    profile = Profile(tmp_path)
    profile.bind_environment("stages")
    training = episode(profile)
    store = ReplayStore(profile)
    assert store.ingest(training.session)
    with store.connect() as db:
        db.execute("UPDATE transitions SET before=?", (b"tampered",))
    with pytest.raises(ValueError, match="disagrees"):
        store.sample(1, 0)
    unfinished = episode(profile, seed=3)
    path = profile.root / "sessions" / unfinished.session / "events.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1])+"\n")
    with pytest.raises(ValueError, match="completed"):
        store.ingest(unfinished.session)


def test_replay_terminal_tampering_is_rejected(tmp_path):
    profile=Profile(tmp_path)
    profile.bind_environment("stages")
    training=episode(profile)
    store=ReplayStore(profile)
    assert store.ingest(training.session)
    with store.connect() as db:
        db.execute("UPDATE transitions SET terminal=1-terminal")
    with pytest.raises(ValueError,match="terminal"):
        store.sample(32,0)
