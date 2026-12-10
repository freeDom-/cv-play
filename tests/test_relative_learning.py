from itertools import permutations
import pytest
torch=pytest.importorskip("torch")

from cvplay import relative_learning as rel
from cvplay.reasoning_artifacts import ReasoningArtifacts


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_relative_permutation_and_spatial_signal():
    frame=torch.zeros(3,24,24)
    frame[0,4:8,5:9]=1
    frame[1,16:19,12:15]=.5
    original=frame.clone()
    result=rel.relative_frame(frame)
    assert result.shape==frame.shape and torch.isfinite(result).all()
    assert 0<=result.min()<=result.max()<=1
    assert result[0,5,6]>result[0,0,0]
    assert result[1,4,5]>result[1,0,0]
    assert torch.equal(frame,original)
    for order in permutations(range(3)):
        assert torch.equal(result,rel.relative_frame(frame[list(order)]))
    assert not torch.equal(result,rel.relative_frame(frame.roll(2,dims=1)))
    assert not rel.relative_frame(torch.ones_like(frame)).any()
    with pytest.raises(ValueError):
        rel.relative_frame(frame.double())


def test_relative_native_matched(tmp_path):
    root=tmp_path/"relative"
    trained=rel.train(root,episodes=2,steps=4,updates=2,seeds=(7,8))
    assert not trained["holdout_evaluated"]
    for row in trained["repetitions"]:
        assert all(m["updates"]==2 and m["sampled"]==32 for m in row["metrics"].values())
        assert row["collisions"]["raw_before_frames"]>0
        assert set(row["collisions"]["representations"])==set(rel.REPRESENTATIONS)
    with pytest.raises(ValueError,match="authorization"):
        rel.evaluate(root,trained["artifact"])
    result=rel.evaluate(root,trained["artifact"],authorize=True)
    assert result["holdout_evaluated"] and not result["promotion"]
    for row in result["repetitions"]:
        assert row["variants"]["palette-cycle"]["action_trace_agreement"]["relative"]==4
    stored=ReasoningArtifacts(root).load(rel.KIND,trained["artifact"])
    stored["repetitions"][0]["collisions"]["raw_before_frames"]=999
    invalid=ReasoningArtifacts(root).save(rel.KIND,stored)
    with pytest.raises(ValueError,match="evidence differs"):
        rel.evaluate(root,invalid,authorize=True)


@pytest.mark.parametrize("seeds",[(7,7),(7,), (True,8)])
def test_invalid_seeds(seeds):
    with pytest.raises(ValueError):
        rel.scope("stages",2,4,2,seeds)


def test_alias_diagnostics_distinguish_raw_and_encoded_collisions():
    from io import BytesIO
    from PIL import Image
    from cvplay.replay import Transition
    def png(color):
        im=Image.new("RGB",(24,24),(0,0,0))
        im.paste(color,(5,5,9,9))
        buf=BytesIO()
        im.save(buf,format="PNG")
        return buf.getvalue()
    a,b=png((255,0,0)),png((0,255,0))
    rows=[Transition("0"*32,0,a,a,"a",1.,"native",True),
          Transition("1"*32,0,b,b,"a",-1.,"native",True)]
    result=rel.collisions(rows)["representations"]
    assert result["plain"]["distinct_states"]==2
    assert result["plain"]["additional_rgb_alias_groups"]==0
    for name in ("canonical","relative"):
        assert result[name]["additional_rgb_alias_groups"]==1
        assert result[name]["conflicting_reward_terminal"]==1
    with pytest.raises(ValueError):
        rel.collisions([Transition("0"*32,0,a,a,"a",None,"visual_proxy",False)])
