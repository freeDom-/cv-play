from contextlib import closing
import pytest

from cvplay.actions import ExtendedAction
from cvplay.benchmark_v2 import SEEDS, VisualRelay, train_v2, evaluate_v2, evaluate_frozen_v2
from cvplay.relative import Anchor, RelativeSkill
from cvplay.storage import Profile


def test_relay_splits_and_mechanics():
    env = VisualRelay()
    frames = []
    for split,seeds in SEEDS.items():
        seen = set()
        for seed in seeds:
            env.reset(seed)
            first = env.observe().digest
            seen.add(first)
            env.reset(seed)
            assert env.observe().digest == first
            for i in range(2 if split=="holdout" else 1):
                action = ExtendedAction.parse(dict(kind="click",point=[(env.x+16)/319,(env.y+16)/239],button="left"))
                outcome = env.act(action)
                assert outcome.terminal == (i==env.required-1)
            assert outcome.reward == 1
        frames.append(seen)
    assert not (frames[0]&frames[1] or frames[0]&frames[2] or frames[1]&frames[2])
    with pytest.raises(ValueError):
        env.reset(0)


def test_frozen_visual_policy_transfers_to_relay():
    skill = RelativeSkill(Anchor((7,6,1)), ExtendedAction.parse(dict(kind="click",point=[0,0],button="left")))
    result = evaluate_frozen_v2([skill])
    assert result["summary"]["candidate"]["success_rate"] == 1
    assert result["summary"]["candidate"]["mean_steps"] == 2
    assert result["summary"]["empty"]["native_reward_episodes"] == 0
    assert result["summary"]["candidate"]["http_requests"] == 0
    assert not result["promotion"] and not result["recordings_retained"]
    assert all(row["reward_delta"] == 1 for row in result["paired"])


def test_training_never_resets_holdout_and_manifest_is_pinned(tmp_path,monkeypatch):
    reset = VisualRelay.reset
    seen = []
    def track(self,seed):
        seen.append(seed)
        return reset(self,seed)
    monkeypatch.setattr(VisualRelay,"reset",track)
    root = tmp_path/"relay"
    result = train_v2(root,max_steps=2)
    assert set(seen)==set(SEEDS["train"])|set(SEEDS["development"])
    assert not result["holdout_evaluated"]
    profile = Profile(root)
    with closing(profile.connect()) as db:
        before = db.execute("SELECT COUNT(*) FROM evidence").fetchone()
    seen.clear()
    report = evaluate_v2(root,max_steps=2)
    assert set(seen)==set(SEEDS["holdout"])
    assert report["manifest"]==result["manifest"]
    with closing(profile.connect()) as db:
        assert db.execute("SELECT COUNT(*) FROM evidence").fetchone()==before
    with pytest.raises(ValueError):
        evaluate_v2(root,max_steps=3)
    with pytest.raises(FileExistsError):
        train_v2(root,max_steps=2)
    profile.set_setting("benchmark_v2_manifest",{})
    with pytest.raises(ValueError,match="manifest"):
        evaluate_v2(root,max_steps=2)
    missing = tmp_path/"missing"
    with pytest.raises(ValueError):
        evaluate_v2(missing)
    assert not missing.exists()
