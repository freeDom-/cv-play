import pytest
torch=pytest.importorskip("torch")

from cvplay import adaptive_exploration as ae


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_schedule_uses_completed_native_successes_only():
    failures=[False]*12
    wins=[False]*8+[True]*4
    base=ae.epsilon(12,16,failures,adaptive=False)
    assert ae.epsilon(12,16,failures,adaptive=True)==pytest.approx(.75)
    assert ae.epsilon(12,16,wins,adaptive=True)==base
    assert ae.epsilon(3,16,[False]*3,adaptive=True)==ae.epsilon(3,16,[False]*3,adaptive=False)
    with pytest.raises(ValueError):
        ae.epsilon(12,16,[False]*13,adaptive=True)
    with pytest.raises(ValueError):
        ae.epsilon(12,16,[0]*12,adaptive=True)


def test_scope_and_disjoint_repetition_bands():
    a=ae.scope("stages",24,32,2,7,0)
    b=ae.scope("stages",24,32,2,8,1)
    assert a["checkpoints"]==[4,12,24]
    assert len(a["training_seeds"])==24
    assert not set(a["training_seeds"]) & set(b["training_seeds"])
    for split in ("development","holdout"):
        assert not set(a["seeds"][split]) & set(b["seeds"][split])
    with pytest.raises(ValueError,match="budget"):
        ae.scope("stages",48,64,2,7)
    with pytest.raises(ValueError,match="budget"):
        ae.scope("stages",8,4,True,7)


def test_online_native_matched_budget_and_holdout(tmp_path):
    from cvplay.reasoning_artifacts import ReasoningArtifacts
    root=tmp_path/"adaptive"
    run=ae.train(root,game="stages",episodes=8,steps=4,updates=1)
    assert not run["holdout_evaluated"]
    assert set(run["training"])==set(ae.LEARNERS)
    for a,rows in run["training"].items():
        successes=[]
        for i,row in enumerate(rows):
            assert row["epsilon"]==ae.epsilon(i,8,successes,adaptive=a=="adaptive-frontier")
            successes.append(row["positive_terminal"])
    for stage in run["stages"]:
        assert all(m["optimizer_steps"]==stage["episodes"] and m["sampled_windows"]==16*stage["episodes"]
                   for m in stage["metrics"].values())
        assert len({m["sample_rng_sha256"] for m in stage["metrics"].values()})==1
    with pytest.raises(ValueError,match="authorization"):
        ae.evaluate(root,run["artifact"])
    result=ae.evaluate(root,run["artifact"],authorize=True)
    assert result["holdout_evaluated"] and not result["promotion"]
    assert len(result["stages"][-1]["paired_reward_delta"]["adaptive-minus-frontier"])==4
    stored=ReasoningArtifacts(root).load(ae.KIND,run["artifact"])
    stored["training"]["adaptive-frontier"][0]["epsilon"]=.1
    invalid=ReasoningArtifacts(root).save(ae.KIND,stored)
    with pytest.raises(ValueError,match="evidence differs"):
        ae.evaluate(root,invalid,authorize=True)


def test_adaptive_floor_depends_only_on_last_four_completed_episodes():
    a=[False]*8+[True,False,True,False]
    b=[True]*8+[True,False,True,False]
    assert ae.epsilon(12,16,a,adaptive=True)==ae.epsilon(12,16,b,adaptive=True)
    assert ae.epsilon(12,16,a,adaptive=True)==pytest.approx(.425)
    spec=ae.scope("platformer",16,24,2,7)
    assert spec["max_actions_per_arm"]==384
    assert spec["max_replay_bytes_per_arm"]==ae.MAX_BYTES
