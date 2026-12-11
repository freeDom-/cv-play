from dataclasses import replace
import pytest
torch=pytest.importorskip("torch")

from cvplay import success_conversion as sc
from cvplay import causal_context as ctx
from cvplay.neural_training import state_digest
from cvplay.reasoning_artifacts import ReasoningArtifacts
from cvplay.success_corpus import Corpus
from test_experience_diagnostics import CAPS,episode
from test_causal_context import threads

BLACK=(0,0,0)
RED=(255,0,0)
GREEN=(0,255,0)


def test_success_labels_are_native_causal_and_deduplicated():
    a=episode("a"*32,[BLACK,RED,GREEN],["a","s"],[0,1])
    b=episode("b"*32,[RED,BLACK],["d"],[-1])
    duplicate=[replace(t,session="c"*32) for t in a]
    items,positive=sc.datasets(Corpus([a,b,duplicate],CAPS))
    assert len(items)==3 and positive==(0,1)
    assert items[1].context.actions==("a",)
    assert items[2].context.actions==()
    policy=ctx.Policy(CAPS.keys,7,"actions")
    before=state_digest(policy)
    trainer=sc.CloneTrainer(policy)
    x,h,labels=sc.batch_inputs(policy,items)
    assert labels.tolist()==[0,1,2]
    assert not h[0].any() and not h[2].any()
    assert trainer.update([items[0],items[1]])>=0
    assert trainer.updates==1 and state_digest(policy)!=before


def test_native_conversion_and_reconstruction(tmp_path):
    root=tmp_path/"conversion"
    run=sc.train(root,game="stages",episodes=2,steps=4,updates=2)
    assert not run["holdout_evaluated"]
    for s in run["stages"]:
        d,a,b=(s["metrics"][arm] for arm in sc.LEARNERS)
        assert d["sampled"]==a["sampled"]==16*s["updates"]
        assert d["sampling_sha256"]==a["sampling_sha256"]
        if run["corpus"]["positive_labels"]:
            assert b["sampled"]==b["sampled_positive"]==16*s["updates"]
        else:
            assert b["skipped_no_success"] and b["updates"]==0
            assert b["policy_sha256"]==run["initial_sha256"]
            assert b["success_label_accuracy"] is None
    with pytest.raises(ValueError,match="authorization"):
        sc.evaluate(root,run["artifact"])
    result=sc.evaluate(root,run["artifact"],authorize=True)
    assert result["holdout_evaluated"] and not result["promotion"]
    assert set(result["stages"][-1]["holdout"]["results"])==set(sc.ARMS)
    stored=ReasoningArtifacts(root).load(sc.KIND,run["artifact"])
    stored["corpus"]["positive_labels"]+=1
    bad=ReasoningArtifacts(root).save(sc.KIND,stored)
    with pytest.raises(ValueError,match="evidence differs"):
        sc.evaluate(root,bad,authorize=True)


def test_empty_success_is_not_relabelled(tmp_path,monkeypatch):
    spec=sc.scope("stages",2,4,2,7)
    key=spec["capabilities"]["keys"][0]
    a=episode("a"*32,[BLACK,RED],[key],[-1])
    monkeypatch.setattr(sc,"_collect",lambda *args:(a,[],len(a[0].before)+len(a[0].after)))
    monkeypatch.setattr(ctx,"_evaluate",lambda *args,**kwargs:{"results":{a:[] for a in sc.ARMS}})
    run,_=sc._build(spec,tmp_path)
    for s in run["stages"]:
        empty=s["metrics"]["clone-success"]
        assert empty["sampled"]==empty["updates"]==0
        assert empty["skipped_no_success"]
        assert empty["policy_sha256"]==run["initial_sha256"]
