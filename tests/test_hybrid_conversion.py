import pytest
torch=pytest.importorskip("torch")

from cvplay import hybrid_conversion as hc,causal_context as ctx,success_conversion as sc
from cvplay.neural_training import state_digest
from cvplay.success_corpus import Corpus
from test_causal_context import threads
from test_experience_diagnostics import CAPS,episode

BLACK=(0,0,0)
RED=(255,0,0)
GREEN=(0,255,0)


def test_empty_auxiliary_is_exact_dqn_and_one_update_with_success():
    a=episode("a"*32,[BLACK,RED,GREEN],["a","s"],[0,1])
    b=episode("b"*32,[GREEN,BLACK],["d"],[-1])
    items,positive=sc.datasets(Corpus([a,b],CAPS))
    p=ctx.Policy(CAPS.keys,7,"actions")
    q=ctx.Policy(CAPS.keys,7,"actions")
    dqn,hybrid=ctx.Trainer(p),hc.HybridTrainer(q)
    for _ in range(2):
        assert dqn.update(items)==hybrid.update(items,[])
        assert state_digest(p)==state_digest(q)
    assert hybrid.auxiliary_samples==0
    dqn.update(items)
    hybrid.update(items,[items[i] for i in positive])
    assert hybrid.updates==dqn.updates==3
    assert hybrid.auxiliary_samples==2
    assert state_digest(p)!=state_digest(q)
    assert hybrid._auxiliary is None


def test_hybrid_matched_native_holdout(tmp_path):
    root=tmp_path/"hybrid"
    run=hc.train(root,game="stages",episodes=2,steps=4,updates=2)
    assert not run["holdout_evaluated"]
    for s in run["stages"]:
        d,h,b=(s["metrics"][a] for a in ("dqn","hybrid","clone-success"))
        assert d["sampled"]==h["sampled"]==16*s["updates"]
        assert d["sampling_sha256"]==h["sampling_sha256"]
        assert h["aux_sampled"]==b["sampled"]
        assert h["aux_sampling_sha256"]==b["sampling_sha256"]
        if not run["corpus"]["positive_labels"]:
            assert h["policy_sha256"]==d["policy_sha256"]
    with pytest.raises(ValueError,match="authorization"):
        hc.evaluate(root,run["artifact"])
    result=hc.evaluate(root,run["artifact"],authorize=True)
    assert result["holdout_evaluated"] and not result["promotion"]
    assert set(result["stages"][-1]["holdout"]["results"])==set(hc.ARMS)
    assert len(result["stages"][-1]["paired_success_delta"]["hybrid"])==4


def test_hybrid_scope_separated_from_standalone_conversion():
    a=sc.scope("stages",4,16,8,7)
    b=hc.scope("stages",4,16,8,7)
    assert not set(a["training_seeds"]) & set(b["training_seeds"])
    for split in ("development","holdout"):
        assert not set(a["seeds"][split]) & set(b["seeds"][split])
    assert b["auxiliary_weight"]==.25


def test_invalid_auxiliary_does_not_update_policy():
    rows=episode("a"*32,[BLACK,RED],["a"],[1])
    items=ctx.episode_items(rows)
    policy=ctx.Policy(CAPS.keys,7,"actions")
    trainer=hc.HybridTrainer(policy)
    before=state_digest(policy)
    invalid=ctx.episode_items(episode("b"*32,[RED,BLACK],["up"],[1]))
    with pytest.raises(ValueError,match="scope"):
        trainer.update(items,invalid)
    assert trainer.updates==trainer.auxiliary_samples==0
    assert state_digest(policy)==before
