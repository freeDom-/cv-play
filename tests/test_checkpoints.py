from contextlib import closing
import pytest

from cvplay.actions import capabilities_for
from cvplay.benchmarks import BENCHMARKS
from cvplay.checkpoints import CheckpointStore
from cvplay.credit import CreditStore, train_credit, evaluate_credit
from cvplay.storage import Profile


def test_checkpoint_roundtrip_and_selection(tmp_path):
    profile = Profile(tmp_path)
    game = "tictactoe"
    train_credit(profile, game, episodes=2, max_steps=12)
    live = CreditStore(profile,game,capabilities_for(BENCHMARKS[game][0]),create=False)
    store = CheckpointStore(profile,game)
    first = store.save()
    assert store.save() == first
    assert store.load(first) == live.snapshot()
    assert store.active()["generation"] == 0
    assert store.select(first, expected_generation=0, confirm=True)["generation"] == 1
    train_credit(profile,game,episodes=1,max_steps=12)
    second = store.save()
    assert second != first
    store.select(second,expected_generation=1,confirm=True)
    with pytest.raises(RuntimeError):
        store.select(first,expected_generation=1,confirm=True)
    with pytest.raises(ValueError):
        store.select(first,expected_generation=2)
    store.select(first,expected_generation=2,confirm=True)
    reopened = CheckpointStore(Profile(tmp_path),game)
    assert reopened.active() == {"generation":3,"checkpoint":first}
    assert reopened.load(first)[0] == 2
    assert reopened.load_selected() == (first, *reopened.load(first))
    assert live.snapshot()[0] == 3
    report = evaluate_credit(profile,game,max_steps=8,checkpoint=first)
    assert report["revision"] == 2 and report["checkpoint"] == first and not report["promotion"]
    assert evaluate_credit(profile,game,max_steps=8,checkpoint="selected") == report
    assert live.snapshot()[0] == 3


def test_checkpoint_rejects_corruption_and_wrong_scope(tmp_path):
    profile = Profile(tmp_path)
    train_credit(profile,"tictactoe",episodes=1,max_steps=8)
    store = CheckpointStore(profile,"tictactoe")
    ident = store.save()
    with pytest.raises(ValueError):
        CheckpointStore(profile,"platformer")
    with closing(store.connect()) as db, db:
        db.execute("UPDATE checkpoints SET payload=replace(payload,'credit-v1','credit-v2') WHERE id=?", (ident,))
    with pytest.raises(ValueError,match="checksum"):
        store.load(ident)
    with pytest.raises(ValueError):
        store.select(ident,expected_generation=0,confirm=True)
    assert store.active()["generation"] == 0
