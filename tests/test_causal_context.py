import pytest
torch=pytest.importorskip("torch")

from cvplay import causal_context as ctx
from cvplay.core import Observation
from cvplay.neural_training import state_digest
from test_experience_diagnostics import episode,png

KEYS=("a","s","d")
BLACK=(0,0,0)
RED=(255,0,0)
GREEN=(0,255,0)


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_context_is_causal_and_episode_local():
    rows=episode("a"*32,[BLACK,RED,GREEN,BLACK],["a","s","d"],[0,0,1])
    items=ctx.episode_items(rows)
    assert items[0].context.actions==()
    assert items[1].context.actions==("a",)
    assert items[2].context.actions==("a","s")
    assert items[2].after.actions==("s","d")
    assert items[1].context.frames[-1]==rows[1].before
    assert items[1].context.frames[-2]==rows[0].before
    first=ctx.episode_items(episode("b"*32,[GREEN,BLACK],["s"],[1]))[0]
    assert first.context.actions==() and len(set(first.context.frames))==1
    with pytest.raises(ValueError):
        ctx.episode_items(rows[1:])


def test_matched_input_controls_and_exact_reset():
    a=ctx.Context.initial(png(BLACK)).advance("a",png(RED))
    b=ctx.Context.initial(png(GREEN)).advance("s",png(RED))
    x,h=ctx.inputs(a,KEYS,"single")
    y,j=ctx.inputs(b,KEYS,"single")
    assert torch.equal(x,y) and torch.equal(h,j)
    x,h=ctx.inputs(a,KEYS,"frames")
    y,j=ctx.inputs(b,KEYS,"frames")
    assert not torch.equal(x,y) and torch.equal(h,j)
    x,h=ctx.inputs(a,KEYS,"actions")
    y,j=ctx.inputs(b,KEYS,"actions")
    assert torch.equal(x,y) and not torch.equal(h,j)
    assert h.tolist()==[0,0,0,1,0,0]
    assert not ctx.inputs(ctx.Context.initial(png(RED)),KEYS,"frames-actions")[1].any()
    policies=[ctx.Policy(KEYS,7,r) for r in ctx.LEARNERS]
    assert len({state_digest(p) for p in policies})==1
    model=policies[-1].episode()
    first=Observation(png(BLACK),0.)
    second=Observation(png(RED),1.)
    action=model.decide(first,KEYS,[],"").action.key
    with pytest.raises(ValueError,match="history"):
        model.decide(second,KEYS,[],"")
    model.decide(second,KEYS,[dict(before=first.digest,key=action,after=second.digest)],"")
    assert model.context.actions==(action,)
    reset=policies[-1].episode()
    reset.decide(second,KEYS,[],"")
    assert reset.context.actions==()


def test_matched_native_context_and_holdout(tmp_path):
    from cvplay.reasoning_artifacts import ReasoningArtifacts
    root=tmp_path/"context"
    result=ctx.train(root,episodes=2,steps=4,updates=2)
    assert not result["holdout_evaluated"]
    for stage in result["stages"]:
        assert all(m["updates"]==stage["updates"] and m["sampled"]==16*stage["updates"]
                   for m in stage["metrics"].values())
        assert len({m["parameters"] for m in stage["metrics"].values()})==1
    with pytest.raises(ValueError,match="authorization"):
        ctx.evaluate(root,result["artifact"])
    report=ctx.evaluate(root,result["artifact"],authorize=True)
    assert report["holdout_evaluated"] and not report["promotion"]
    assert set(report["stages"][-1]["holdout"]["results"])==set(ctx.ARMS)
    stored=ReasoningArtifacts(root).load(ctx.KIND,result["artifact"])
    stored["stages"][0]["sampling_sha256"]="0"*64
    invalid=ReasoningArtifacts(root).save(ctx.KIND,stored)
    with pytest.raises(ValueError,match="evidence differs"):
        ctx.evaluate(root,invalid,authorize=True)


def test_current_action_and_outcome_do_not_enter_current_input():
    a=ctx.episode_items(episode("a"*32,[BLACK,RED],["a"],[1]))[0]
    b=ctx.episode_items(episode("b"*32,[BLACK,GREEN],["s"],[-1]))[0]
    for representation in ctx.LEARNERS:
        x,h=ctx.inputs(a.context,KEYS,representation)
        y,j=ctx.inputs(b.context,KEYS,representation)
        assert torch.equal(x,y) and torch.equal(h,j)
    assert a.after.actions!=b.after.actions
    with pytest.raises(ValueError,match="scope"):
        ctx.inputs(a.context.advance("up",png(RED)),KEYS,"frames-actions")
