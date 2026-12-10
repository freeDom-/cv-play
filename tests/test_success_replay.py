from dataclasses import replace
import random

import pytest

from cvplay.success_replay import TrajectoryPool
from test_experience_diagnostics import episode

BLACK=(0,0,0)
RED=(255,0,0)
GREEN=(0,255,0)


def test_success_distribution_deduplicates_content_and_retains_uniform_support():
    a=episode("a"*32,[BLACK,RED,GREEN],["a","s"],[0,1])
    b=[replace(t,session="b"*32) for t in a]
    c=episode("c"*32,[RED,BLACK],["d"],[-1])
    pool=TrajectoryPool([a,b,c])
    assert len(pool.success_groups)==1
    assert pool.positive_indices=={0,1,2,3}
    assert pool.distribution(aware=False)==pytest.approx([.2]*5)
    assert pool.distribution(aware=True)==pytest.approx([.35,.35,.1,.1,.1])
    rng=random.Random(7)
    control=random.Random(7)
    chosen=pool.sample(rng,16,aware=True)
    uniform=pool.sample(control,16,aware=False)
    assert rng.getstate()==control.getstate()
    assert chosen==TrajectoryPool([a,b,c]).sample(random.Random(7),16,aware=True)
    assert len(uniform)==len(chosen)==16
    assert all(0<=i<5 for i in chosen)
    assert pool.windows[0].target_parts()==pytest.approx((.95,0.))


def test_no_success_is_exact_uniform_and_truncation_not_success():
    a=episode("a"*32,[BLACK,RED],["a"],[1],terminal=False)
    b=episode("b"*32,[RED,BLACK],["d"],[-1])
    pool=TrajectoryPool([a,b])
    assert not pool.success_groups
    assert pool.distribution(aware=True)==pool.distribution(aware=False)
    assert pool.sample(random.Random(4),16,aware=True)==pool.sample(random.Random(4),16,aware=False)
    assert pool.windows[0].target_parts()==pytest.approx((1.,.95))
    with pytest.raises(ValueError,match="Duplicate"):
        TrajectoryPool([a,a])
    with pytest.raises(ValueError):
        pool.sample(random.Random(4),True,aware=True)


def test_matched_native_replay_experiment(tmp_path):
    torch=pytest.importorskip("torch")
    from cvplay import success_replay as sr
    from cvplay.reasoning_artifacts import ReasoningArtifacts
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        root=tmp_path/"replay"
        result=sr.train(root,episodes=2,steps=4,updates=2)
        assert not result["holdout_evaluated"]
        assert result["diagnostics"]["transitions"]==result["replay_transitions"]
        with pytest.raises(ValueError,match="authorization"):
            sr.evaluate(root,result["artifact"])
        report=sr.evaluate(root,result["artifact"],authorize=True)
        assert report["holdout_evaluated"] and not report["promotion"]
        for stage in report["stages"]:
            assert len(stage["paired_reward_delta"])==4
            assert all(m["sampled"]==16*stage["updates"] for m in stage["metrics"].values())
        stored=ReasoningArtifacts(root).load(sr.KIND,result["artifact"])
        stored["diagnostics"]["positive_terminals"]+=1
        tampered=ReasoningArtifacts(root).save(sr.KIND,stored)
        with pytest.raises(ValueError,match="evidence differs"):
            sr.evaluate(root,tampered,authorize=True)
    finally:
        torch.set_num_threads(old)


def test_distinct_success_trajectories_have_equal_extra_mass():
    a=episode("a"*32,[BLACK,RED,GREEN],["a","s"],[0,1])
    b=episode("b"*32,[GREEN,BLACK],["d"],[1])
    c=episode("c"*32,[RED,BLACK],["d"],[-1])
    pool=TrajectoryPool([a,b,c])
    p=pool.distribution(aware=True)
    uniform=pool.distribution(aware=False)
    assert sum(p)==pytest.approx(1.)
    assert sum(p[i]-.5*uniform[i] for i in (0,1))==pytest.approx(.25)
    assert p[2]-.5*uniform[2]==pytest.approx(.25)
    assert p[3]==pytest.approx(.5*uniform[3])
