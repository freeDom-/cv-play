import pytest
torch=pytest.importorskip("torch")

from cvplay import active_experiment as exp,transfer_probe as probe
from cvplay.core import Action
from cvplay.demo import DemoGame
from cvplay.reasoning_artifacts import ReasoningArtifacts


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_visual_wrappers_preserve_native_feedback():
    for variant in probe.VARIANTS:
        original=DemoGame()
        changed=probe.variant_factory(DemoGame,variant)()
        try:
            original.reset(7)
            changed.reset(7)
            a,b=original.observe(),changed.observe()
            assert (a.digest==b.digest)==(variant=="identity")
            for key in ("a","s","d"):
                first=original.act(Action(key))
                second=changed.act(Action(key))
                assert first==second
                if first.terminal:
                    break
        finally:
            original.close()
            changed.close()


def test_reserved_adapter_and_variant_evaluation(tmp_path):
    root=tmp_path/"curve"
    trained=exp.train(root,games=("stages",),horizons=(2,3),episodes=2,updates=1)
    with pytest.raises(ValueError,match="authorization"):
        probe.evaluate(root,trained["artifact"],source="stages",target="platformer")
    with pytest.raises(ValueError,match="matching"):
        probe.evaluate(root,trained["artifact"],source="stages",target="gates",authorize=True)
    result=probe.evaluate(root,trained["artifact"],source="stages",target="platformer",authorize=True)
    assert result["target_training_actions"]==result["target_optimizer_steps"]==0
    assert not result["promotion"] and not result["unseen_commercial_game_claim"]
    assert set(result["results"])=={"stages","platformer"}
    for variants in result["results"].values():
        assert set(variants)==set(probe.VARIANTS)
        assert variants["identity"]["changed_initial_frames"]==0
        assert variants["palette-cycle"]["changed_initial_frames"]==4
        assert variants["inset"]["changed_initial_frames"]==4
        assert all(len(r["results"]["random"])==4 for r in variants.values())
        baseline=[r["native_action_trace_sha256"] for r in variants["identity"]["results"]["random"]]
        for variant in probe.VARIANTS:
            assert [r["native_action_trace_sha256"] for r in variants[variant]["results"]["random"]]==baseline


def test_target_scope_and_tampered_evidence_fail_before_evaluation(tmp_path,monkeypatch):
    root=tmp_path/"curve"
    trained=exp.train(root,games=("stages","platformer"),horizons=(2,3),episodes=2,updates=1)
    monkeypatch.setattr(probe,"variant_factory",lambda *a:pytest.fail("Premature target access"))
    with pytest.raises(ValueError,match="reserved"):
        probe.evaluate(root,trained["artifact"],source="stages",target="platformer",authorize=True)
    root2=tmp_path/"second"
    trained=exp.train(root2,games=("stages",),horizons=(2,3),episodes=2,updates=1)
    store=ReasoningArtifacts(root2)
    raw=store.load(exp.KIND,trained["artifact"])
    raw["games"]["stages"]["stages"][0]["metrics"]["guided"]["policy_sha256"]="0"*64
    bad=store.save(exp.KIND,raw)
    with pytest.raises(ValueError,match="evidence differs"):
        probe.evaluate(root2,bad,source="stages",target="platformer",authorize=True)
