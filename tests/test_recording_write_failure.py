import errno
import json
import sqlite3

import pytest
from PIL import Image

from cvplay.core import Action, Observation, Outcome, Skill
from cvplay.hybrid import run_hybrid
from cvplay.live_diagnostics import failure, record_failure
from cvplay.storage import Profile, Recording, RecordingWriteError
from test_hybrid import Game


def test_partial_event_append_rolls_back_and_latches(tmp_path, monkeypatch):
    recording = Recording(tmp_path)
    log = recording.path / "events.jsonl"
    before = log.read_bytes()

    def partial(handle, data):
        handle.write(data[:5])
        raise OSError(errno.ENOSPC, "private path")

    monkeypatch.setattr(Recording, "_write_all", staticmethod(partial))
    with pytest.raises(RecordingWriteError) as error:
        recording.event("session_end", steps=0)
    assert log.read_bytes() == before
    row = record_failure(recording, error.value, stage="recording")
    assert row["error_code"] == "recording_disk_full"
    assert row["recording_operation"] == "event"
    assert not row["terminal_record_written"] and not row["recording_complete"]
    assert "private path" not in json.dumps(row)
    with pytest.raises(RecordingWriteError):
        recording.event("session_end", steps=0)
    assert log.read_bytes() == before


def test_failed_frame_not_published_or_reused(tmp_path, monkeypatch):
    recording = Recording(tmp_path)
    obs = Observation.from_image(Image.new("RGB", (4, 4), "red"))

    def partial(handle, data):
        handle.write(data[:5])
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setattr(Recording, "_write_all", staticmethod(partial))
    with pytest.raises(RecordingWriteError) as error:
        recording.frame(obs)
    assert failure(error.value)["recording_operation"] == "frame"
    assert list(recording.path.iterdir()) == [recording.path / "events.jsonl"]
    with pytest.raises(RecordingWriteError):
        recording.frame(obs)


@pytest.mark.parametrize("after_dispatch", [False, True])
def test_recording_failure_stops_hybrid_input_and_closes(tmp_path, monkeypatch, after_dispatch):
    class Nonterminal(Game):
        def observe(self):
            return Observation.from_image(Image.new("RGB", (4, 4), "blue" if self.actions else "red"))

        def act(self, action):
            self.actions.append(action)
            return Outcome(1., False)

    recording = Recording(tmp_path)
    env = Nonterminal()
    write = Recording._write_all

    def fail(handle, data):
        if (after_dispatch and env.actions and data.startswith(bytes.fromhex("89504e47"))) or (
                not after_dispatch and b'"event":"action_request"' in data):
            handle.write(data[:5])
            raise OSError(errno.ENOSPC, "full")
        write(handle, data)

    monkeypatch.setattr(Recording, "_write_all", staticmethod(fail))
    with pytest.raises(RecordingWriteError) as error:
        run_hybrid(env, [Skill(.5, .5, (255, 0, 0), 0, Action("a"))],
                   lambda obs: None, seconds=2, max_requests=0, recording=recording)
    assert env.closed and len(env.actions) == int(after_dispatch)
    row = record_failure(recording, error.value, stage="scheduler")
    assert row["error_code"] == "recording_disk_full"
    assert not row["recording_complete"]
    events = [json.loads(line) for line in (recording.path / "events.jsonl").read_text().splitlines()]
    assert not any(e["event"] == "session_end" for e in events)
    assert sum(e["event"] == "action_request" for e in events) == int(after_dispatch)
    assert not any(e["event"] == "action_result" for e in events)


def test_constructor_disk_full_is_diagnosed(tmp_path, monkeypatch):
    def fail(handle, data):
        raise OSError(errno.ENOSPC, "full")
    monkeypatch.setattr(Recording, "_write_all", staticmethod(fail))
    with pytest.raises(RecordingWriteError) as error:
        Recording(tmp_path)
    row = failure(error.value)
    assert row["error_code"] == "recording_disk_full" and not row["recording_complete"]
    assert len(row["session"]) == 32


def test_sqlite_full_leaves_completed_recording_and_stops_learning(tmp_path, monkeypatch):
    from cvplay.live_learning import LearningLedger
    from cvplay.live_learning_run import run
    from cvplay.moving import MovingPuzzle
    profile = Profile(tmp_path)

    def fail(*args, **kwargs):
        error = sqlite3.OperationalError("private database path")
        error.sqlite_errorcode = sqlite3.SQLITE_FULL
        raise error

    monkeypatch.setattr(LearningLedger, "commit", fail)
    with pytest.raises(sqlite3.OperationalError) as error:
        run(profile, "moving", authorize=True, authorize_learning=True,
            seconds=10, episodes=2, actions=64)
    row = failure(error.value)
    assert row["error_code"] == "storage_full" and row["stage"] == "evidence_commit"
    assert row["recording_complete"] and not row["learning_committed"]
    assert len(list((tmp_path / "sessions").iterdir())) == 1
    assert LearningLedger(profile, "moving", MovingPuzzle.action_capabilities).summary()["trials"] == 0
    events = (tmp_path / "sessions" / row["session"] / "events.jsonl").read_text().splitlines()
    assert json.loads(events[-1])["event"] == "session_end"
