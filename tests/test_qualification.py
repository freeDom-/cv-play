import pytest
from cvplay.qualification_games import LaneRace,TurnQuest,SupplyStrategy
from cvplay.qualification import train_suite,evaluate_suite,SEEDS,GAMES
from cvplay.core import Action


@pytest.mark.parametrize("factory",[LaneRace,TurnQuest,SupplyStrategy])
def test_fixture_reset_and_authorized_actions(factory):
    env=factory()
    env.reset(SEEDS["train"][0]);before=env.observe().digest
    env.reset(SEEDS["train"][0]);assert env.observe().digest==before
    env.reset(SEEDS["holdout"][0]);assert env.observe().digest!=before
    with pytest.raises(ValueError):
        env.act(Action("z"))
    for _ in range(env.limit):
        result=env.act(Action("a"))
        assert result.reward in (-1,0,1)
        if result.terminal:break
    assert result.terminal
    env.close()


def test_frozen_multi_genre_qualification(tmp_path,monkeypatch):
    reset=LaneRace.reset
    seen=[]
    def traced(self,seed):
        seen.append(seed);return reset(self,seed)
    monkeypatch.setattr(LaneRace,"reset",traced)
    root=tmp_path/"suite"
    report=train_suite(root,games=("racing","rpg"),steps=3)
    assert not report["holdout_evaluated"] and not report["promotion"]
    assert not set(seen)&set(SEEDS["holdout"])
    seen.clear()
    result=evaluate_suite(root,report["artifact"])
    assert result["holdout_evaluated"] and not result["promotion"]
    assert set(SEEDS["holdout"])<=set(seen)
    assert set(result["games"])=={"racing","rpg"} and result["total_games"]==2
    for row in result["games"].values():
        assert row["holdout_initial_frame_overlap"]==0
        arms=row["holdout"]["results"]
        assert all([r["seed"] for r in values]==list(SEEDS["holdout"]) for values in arms.values())
        assert all(r["steps"]<=3 and not r["http_requests"] for values in arms.values() for r in values)


def test_fixtures_have_reachable_positive_terminal():
    for factory in (LaneRace,TurnQuest,SupplyStrategy):
        for seed in SEEDS["train"]+SEEDS["holdout"]:
            env=factory();env.reset(seed)
            keys={move:key for key,move in env.controls.items()}
            for _ in range(env.limit):
                # Test-only oracle establishes fixture solvability, never used
                # by the learner or supplied to the qualification policy.
                if factory is LaneRace:
                    move=("left" if env.lane>0 else "right") if env.track[env.distance]==env.lane else "forward"
                elif factory is TurnQuest:
                    move="collect" if env.position in env.locations else "travel"
                else:
                    move="collect" if env.resources<2 else "build" if env.capacity<2 else "deliver"
                outcome=env.act(Action(keys[move]))
                if outcome.terminal:
                    break
            assert outcome.terminal and outcome.reward==1
            env.close()


def test_invalid_second_catalog_prevents_all_holdout_access(tmp_path,monkeypatch):
    from cvplay.reasoning_artifacts import ReasoningArtifacts
    from cvplay.qualification import KIND
    root=tmp_path/"suite"
    report=train_suite(root,games=("racing","rpg"),steps=1)
    payload=ReasoningArtifacts(root).load(KIND,report["artifact"])
    payload["games"]["rpg"]["policy_sha256"]="0"*64
    ident=ReasoningArtifacts(root).save(KIND,payload)
    reset=LaneRace.reset
    seen=[]
    def traced(self,seed):
        seen.append(seed);return reset(self,seed)
    monkeypatch.setattr(LaneRace,"reset",traced)
    with pytest.raises(ValueError,match="evidence differs"):
        evaluate_suite(root,ident)
    assert not set(seen)&set(SEEDS["holdout"])
