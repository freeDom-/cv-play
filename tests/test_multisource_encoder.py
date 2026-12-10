import pytest
torch=pytest.importorskip("torch")

from cvplay import multisource_encoder as multi
from cvplay.reasoning_artifacts import ReasoningArtifacts


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_source_scope_is_canonical_and_target_excluded():
    a=multi.scope(("gates","stages"),"platformer",2,4,2,7,"plain")
    b=multi.scope(("stages","gates"),"platformer",2,4,2,7,"plain")
    assert a==b
    assert a["reserved_target"] not in a["source_specs"]
    with pytest.raises(ValueError):
        multi.scope(("stages","gates"),"gates",2,4,2,7,"plain")


def test_balanced_encoder_and_reconstruction(tmp_path):
    root=tmp_path/"multi"
    trained=multi.train(root,episodes=2,steps=4,updates=2)
    assert trained["checkpoint"]["samples"]=={"gates":16,"stages":16}
    assert trained["checkpoint"]["optimizer_steps"]==2
    assert not trained["checkpoint"]["reward_used"] and not trained["target_accessed"]
    assert trained["checkpoint"]["sha256"]!=trained["checkpoint"]["initial_sha256"]
    stored,encoder=multi.rebuild(root,trained["artifact"])
    assert not any(p.requires_grad for p in encoder.parameters())
    assert stored["checkpoint"]["sha256"]==trained["checkpoint"]["sha256"]
    assert set(stored["development_probes"])=={"gates","stages"}
    stored["checkpoint"]["samples"]["gates"]=99
    invalid=ReasoningArtifacts(root).save(multi.KIND,stored)
    with pytest.raises(ValueError,match="evidence differs"):
        multi.rebuild(root,invalid)


def test_reserved_target_factory_never_called(monkeypatch,tmp_path):
    def forbidden(*args,**kwargs):
        raise AssertionError("reserved target instantiated")
    monkeypatch.setitem(multi.GAMES,"platformer",(forbidden,"reserved"))
    report=multi.train(tmp_path/"bank",episodes=2,steps=4,updates=1)
    stored,_=multi.rebuild(tmp_path/"bank",report["artifact"])
    for probe in stored["development_probes"].values():
        assert 1<=probe["pretrained"]["distinct_resized_rgb_inputs"]
        assert "distinct_input_cosine" in probe["pretrained"]
    assert stored["target_actions"]==stored["target_updates"]==0


def test_representation_scope_rejects_nonstring():
    with pytest.raises(ValueError):
        multi.scope(("stages","gates"),"platformer",2,4,2,7,["plain"])
