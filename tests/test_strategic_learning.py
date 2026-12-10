from collections import Counter
import pytest
torch=pytest.importorskip("torch")
from cvplay.actions import ActionCapabilities
from cvplay import strategic_learning as s


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def test_frontier_prefers_supported_route_and_rejects_terminal():
    ledger=s.FrontierLedger(ActionCapabilities(("a","s")))
    ledger.counts.update({("start","a"):3,("start","s"):3})
    ledger.edges["start","a"]=Counter({("next",False):3})
    ledger.edges["start","s"]=Counter({("other",True):3})
    assert ledger.exploration_choices("start",Counter(),Counter())==("a",)
    ledger.edges["start","a"][("wrong",False)]=3
    assert ledger.successor("start","a") is None
    assert ledger.successor("start","s") is None
    assert set(ledger.exploration_choices("new",Counter(),Counter()))=={"a","s"}


def test_factorial_native_training_and_frozen_holdout(tmp_path):
    root=tmp_path/"strategic"
    trained=s.train(root,game="gates",episodes=2,steps=4,updates=1)
    assert not trained["holdout_evaluated"]
    for arm,m in trained["metrics"].items():
        assert m["optimizer_steps"]==2
        assert m["sampled_windows"]==32
        assert m["native_window_steps"]>=32
        if arm.endswith("one"):
            assert m["native_window_steps"]==32
        assert not m["collection"]["intrinsic_reward"]
    result=s.evaluate(root,trained["artifact"],authorize=True)
    assert result["holdout_evaluated"] and not result["promotion"]
    with pytest.raises(ValueError,match="authorization"):
        s.evaluate(root,trained["artifact"])
