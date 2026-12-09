from dataclasses import replace
from io import BytesIO
import random

from PIL import Image
import pytest

torch=pytest.importorskip("torch")

from cvplay.core import Observation
from cvplay.replay import Transition
from cvplay.temporal_dqn import (TemporalPolicy, TemporalTrainer, episode_transitions,
                                 encode_stack, initial_stack, shift_stack)


def frames():
    result=[]
    for color in ((255,0,0),(0,255,0),(0,0,255),(255,255,0)):
        data=BytesIO()
        Image.new("RGB",(48,48),color).save(data,format="PNG")
        result.append(data.getvalue())
    return result


def episode(terminal=True):
    f=frames()
    return [Transition("a"*32,i,f[i],f[i+1],"a",float(i==2),"native",terminal and i==2)
            for i in range(3)]


def test_causal_stacks_and_equal_capacity_control():
    f=frames()
    rows=episode_transitions(episode())
    assert rows[0].before==(f[0],)*3
    assert rows[0].after==(f[0],f[0],f[1])
    assert rows[1].before==rows[0].after
    assert rows[2].after==(f[1],f[2],f[3])
    assert torch.equal(encode_stack(rows[0].before,True),encode_stack(rows[0].before,False))
    a=(f[0],f[1],f[3])
    b=(f[2],f[1],f[3])
    assert not torch.equal(encode_stack(a,True),encode_stack(b,True))
    assert torch.equal(encode_stack(a,False),encode_stack(b,False))
    p=TemporalPolicy(("a","s"),7,temporal=True)
    c=TemporalPolicy(("a","s"),7,temporal=False)
    assert p.export_state()==c.export_state()


@pytest.mark.parametrize("change",[{"step":3},{"session":"b"*32},{"before":b"wrong"},
                                   {"reward_source":"visual_proxy"},{"reward":None}])
def test_invalid_sequence(change):
    rows=episode()
    rows[1]=replace(rows[1],**change)
    with pytest.raises(ValueError):
        episode_transitions(rows)
    with pytest.raises(ValueError):
        episode_transitions(episode()[1:])


def test_fresh_episode_and_random_actions_keep_history():
    p=TemporalPolicy(("a","s"),7)
    a=p.episode(rng=random.Random(3),epsilon=1)
    f=frames()
    history=[]
    for i,png in enumerate(f[:3]):
        obs=Observation(png,0.)
        decision=a.decide(obs,p.keys,history,"")
        history.append(dict(before=obs.digest,key=decision.action.key,
                            after=Observation(f[i+1],0.).digest))
    assert a.stack==tuple(f[:3])
    b=p.episode()
    b.decide(Observation(f[3],0.),p.keys,[],"")
    assert b.stack==(f[3],)*3
    with pytest.raises(ValueError,match="scope"):
        b.decide(Observation(f[3],0.),("z",),[],"")
    with pytest.raises(ValueError,match="history"):
        a.decide(Observation(f[0],0.),p.keys,history,"")
    with pytest.raises(ValueError,match="history"):
        b.decide(Observation(f[3],0.),p.keys,[],"")


def test_native_truncation_training_and_frozen_comparison(tmp_path):
    from cvplay.qualification_v2 import train_comparison,evaluate_comparison
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        p=TemporalPolicy(("a","s"),7)
        trainer=TemporalTrainer(p)
        initial=p.export_state()
        rows=episode_transitions(episode(False))
        assert not rows[-1].native.terminal
        for _ in range(8):
            assert trainer.update(rows)>=0
        assert p.export_state()!=initial
        assert trainer.target.export_state()==p.export_state()
        root=tmp_path/"comparison"
        trained=train_comparison(root,games=("racing",),algorithms=("temporal-dqn-v1","temporal-control-v1"),
                                 episodes=2,steps=4,repetitions=1)
        arms=trained["games"]["racing"]["algorithms"]
        for name,distinct in (("temporal-dqn-v1",True),("temporal-control-v1",False)):
            row=arms[name][0]
            assert row["updates"]==2
            assert row["temporal"]["distinct_history"] is distinct
            assert row["temporal"]["replay_items"]==sum(r["steps"] for r in row["training"])
        assert not trained["holdout_evaluated"]
        assert evaluate_comparison(root,trained["artifact"])["holdout_evaluated"]
    finally:
        torch.set_num_threads(previous)
