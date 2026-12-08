import pytest
from PIL import Image, ImageDraw

from cvplay.core import Observation
from cvplay.perception import LocalPerception
from cvplay.storage import Recording
from cvplay.temporal import ObservationHistory, analyze_temporal, changes, describe_effect


def frame(x):
    im = Image.new("RGB", (320,240), "black")
    ImageDraw.Draw(im).rectangle((x,40,x+39,79), fill="red")
    return Observation.from_image(im)


def test_motion_history_and_effects():
    detector = LocalPerception()
    a,b,c = [detector.perceive(frame(x)) for x in (20,60,100)]
    assert changes(a,b)["moved"][0]["delta"][0] > .1
    history = ObservationHistory(2)
    for i, scene in enumerate((a,b,c)):
        history.append(i,scene)
    assert len(history.samples) == 2
    with pytest.raises(ValueError):
        history.append(0,a)
    assert describe_effect(a,[a,b,c])["status"] == "delayed"
    assert describe_effect(a,[b,a])["status"] == "transient"
    assert describe_effect(a,[a,a])["status"] == "unchanged"
    assert not describe_effect(a,[b,c])["causal"]


def recording(root):
    rec = Recording(root)
    a,b = frame(20),frame(80)
    first,second = rec.frame(a),rec.frame(b)
    rec.event("initial_observation",frame=first)
    rec.event("action_request",step=0,key="a",before=first)
    rec.event("action_result",step=0,after=first,reward=0,reward_source="native")
    rec.event("temporal_sample",step=0,frame=second)
    rec.event("session_end")
    return rec,second


def test_recording_temporal_analysis(tmp_path):
    rec,_ = recording(tmp_path)
    result = analyze_temporal(tmp_path,rec.id)
    assert result["complete"]
    row, = result["transitions"]
    assert row["status"] == "delayed"
    assert row["reward"] == 0 and row["reward_source"] == "native"
    assert not result["promotion"]


def test_tampered_frame_refused(tmp_path):
    rec,name = recording(tmp_path)
    (rec.path/name).write_bytes(frame(120).png)
    with pytest.raises(ValueError,match="hash mismatch"):
        analyze_temporal(tmp_path,rec.id)


def test_legacy_immediate_recording(tmp_path):
    rec = Recording(tmp_path)
    a,b = rec.frame(frame(20)),rec.frame(frame(80))
    rec.event("initial_observation",frame=a)
    rec.event("action_request",step=0,key="a",before=a)
    rec.event("action_result",step=0,after=b,reward=None,reward_source="visual_proxy")
    rec.event("session_end")
    row, = analyze_temporal(tmp_path,rec.id)["transitions"]
    assert row["status"] == "changed_through_window"
    assert row["reward"] is None and row["reward_source"] == "visual_proxy"


def test_passive_sampling_in_episode(tmp_path, monkeypatch):
    from cvplay.core import Action, Decision, Outcome
    from cvplay.engine import run_episode
    from cvplay.storage import Profile

    class Env:
        allowed_keys = ("a",)
        def __init__(self):
            self.acted = False
            self.after_observations = 0
            self.closed = False
        def observe(self):
            if self.acted:
                self.after_observations += 1
            return frame(80 if self.after_observations > 1 else 20)
        def act(self, action):
            self.acted = True
            return Outcome(0,False)
        def close(self):
            self.closed = True

    class Model:
        def decide(self, obs, allowed_keys, history, goal):
            return Decision(Action("a"))

    env = Env()
    monkeypatch.setattr("cvplay.engine.time.sleep", lambda _: None)
    result = run_episode(env, Profile(tmp_path), Model(), "test",
                         max_steps=1, temporal_samples=2)
    assert env.closed and result.reward == 0 and result.steps == 1
    row, = analyze_temporal(tmp_path, result.session)["transitions"]
    assert row["status"] == "delayed" and len(row["samples"]) == 3
