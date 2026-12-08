import json
from contextlib import closing

import pytest

gym = pytest.importorskip("gymnasium")
pytest.importorskip("pygame")

from cvplay.core import Action
from cvplay.external_games import EXTERNAL_GAMES, FrozenLake, MountainCar, train_external, evaluate_external, external_report, HORIZON
from cvplay.storage import Profile


@pytest.mark.parametrize("game",list(EXTERNAL_GAMES))
def test_real_provider_render_reset_action_and_close(game):
    factory,_=EXTERNAL_GAMES[game]
    env=factory()
    try:
        env.reset(123)
        before=env.observe()
        assert before.png.startswith(b"\x89PNG")
        with pytest.raises(ValueError):
            env.act(Action("z"))
        result=env.act(Action(factory.allowed_keys[0]))
        assert result.reward is not None
        env.reset(123)
        assert env.observe().digest==before.digest
    finally:
        env.close()
    with pytest.raises(RuntimeError):
        env.observe()


def test_frozen_lake_learns_from_pixels_and_native_rewards(tmp_path):
    profile=Profile(tmp_path)
    game="external-frozen-lake"
    report=train_external(profile,game,episodes=100,max_steps=40,authorize=True)
    assert report["revision"]==100 and report["accepted"]>0
    evaluation=evaluate_external(Profile(tmp_path),game,max_steps=40,authorize=True)
    baseline=evaluation["baseline"]
    candidate=evaluation["candidate"]
    print("EXTERNAL_BENCHMARK",json.dumps({"baseline":baseline,"candidate":candidate},sort_keys=True))
    assert candidate["positive_terminal_rate"]>baseline["positive_terminal_rate"]
    assert candidate["mean_return_within_budget"]>baseline["mean_return_within_budget"]
    assert candidate["positive_terminal_rate"]>=.75
    assert candidate["http_requests"]==baseline["http_requests"]==0
    assert evaluation["promotion"] is False
    assert external_report(Profile(tmp_path),evaluation["id"]) == evaluation
    assert not evaluation["recordings_retained"]
    assert profile.champion()==(None,[])
    with closing(profile.connect()) as db:
        assert db.execute("SELECT COUNT(*) FROM credit_episodes").fetchone()[0]==100


def test_explicit_authorization_and_scope(tmp_path,monkeypatch):
    profile=Profile(tmp_path)
    with pytest.raises(ValueError,match="authorization"):
        train_external(profile,"external-frozen-lake")
    with pytest.raises(ValueError,match="authorization"):
        evaluate_external(profile,"external-frozen-lake")
    profile.check_environment("other")
    report=train_external(profile,"external-frozen-lake",episodes=1,max_steps=2,authorize=True)
    assert report["provider"]["game_id"]=="FrozenLake-v1"
    original=FrozenLake.scope
    monkeypatch.setattr(FrozenLake,"scope",classmethod(lambda cls: dict(original(),adapter_version=2)))
    with pytest.raises(ValueError,match="scope changed"):
        evaluate_external(profile,"external-frozen-lake",max_steps=2,authorize=True)


def test_native_truncation_not_terminal():
    env=MountainCar()
    try:
        env.reset(0)
        for _ in range(HORIZON):
            result=env.act(Action("b"))
            assert not result.terminal
        with pytest.raises(RuntimeError,match="not active"):
            env.act(Action("b"))
        env.reset(0)
        assert not env.act(Action("b")).terminal
    finally:
        env.close()
        env.close()


def test_no_observation_before_reset():
    env=FrozenLake()
    try:
        with pytest.raises(RuntimeError):
            env.observe()
    finally:
        env.close()
