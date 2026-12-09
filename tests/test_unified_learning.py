from contextlib import closing
import json

import pytest

from cvplay.qualification_v2 import GAMES, SEEDS as OLD_SEEDS
from cvplay.unified_learning import UnifiedRun, SEEDS, scope
from cvplay.storage import canonical


def test_fresh_public_seeds_and_budget():
    assert not set().union(*SEEDS.values()) & set().union(*OLD_SEEDS.values())
    spec = scope(("racing",), 2, 8, 2, False)
    assert spec["pilot_steps"] == 4 and spec["refine_episodes"] == 4
    for args in ((True,8,2,False),(2,3,2,False),(2,8,4,False),(2,8,2,1)):
        with pytest.raises(ValueError):
            scope(("racing",), *args)


def test_durable_game_boundaries_and_holdout(tmp_path, monkeypatch):
    from cvplay import unified_learning as unified
    seen = []
    original = unified._evaluate
    def traced(name, frozen, spec, repetition, split):
        seen.append((name, split))
        return original(name, frozen, spec, repetition, split)
    monkeypatch.setattr(unified, "_evaluate", traced)
    run = UnifiedRun.create(tmp_path/"run", games=("racing", "strategy"),
                            episodes=2, steps=4, repetitions=1)
    with pytest.raises(ValueError):
        run.advance(holdout=True)
    assert run.advance()["completed"] == 1
    reopened = UnifiedRun(run.root)
    assert reopened.status()["state"] == "created"
    assert reopened.advance()["state"] == "ready"
    assert not any(split == "holdout" for _, split in seen)
    assert reopened.detail("racing")["holdout"] is None
    seen.clear()
    result = reopened.advance(holdout=True)
    first_holdout = next(i for i, (_, split) in enumerate(seen) if split == "holdout")
    assert {name for name, split in seen[:first_holdout] if split == "development"} == {"racing", "strategy"}
    assert result["state"] == "complete" and result["holdout_evaluated"]
    assert result["qualified_games"] in (0,1,2) and not result["promotion"]
    with pytest.raises(ValueError):
        reopened.advance(holdout=True)


def test_tampering_blocks_all_holdout(tmp_path, monkeypatch):
    from cvplay import unified_learning as unified
    run = UnifiedRun.create(tmp_path/"run", games=("racing",), episodes=2,
                            steps=4, repetitions=1)
    run.advance()
    with closing(run.connect(True)) as db, db:
        raw = json.loads(db.execute("SELECT training FROM games").fetchone()[0])
        raw["pilot_rank_before_refine"] = [999, 999, 999]
        db.execute("UPDATE games SET training=?", (canonical(raw),))
    original = unified._evaluate
    def traced(name, frozen, spec, repetition, split):
        assert split != "holdout"
        return original(name, frozen, spec, repetition, split)
    monkeypatch.setattr(unified, "_evaluate", traced)
    with pytest.raises(ValueError, match="evidence differs"):
        run.advance(holdout=True)
    assert run.status()["state"] == "failed"
    assert not run.status()["holdout_evaluated"]


def test_overview_and_corrupt_boundary(tmp_path, monkeypatch):
    run = UnifiedRun.create(tmp_path/"run", games=("racing",), episodes=2,
                            steps=4, repetitions=1)
    assert run.overview() == {"state":"created","completed":0,"total":1}
    run.advance()
    def fail(_):
        raise AssertionError("Overview must not decode game reports")
    monkeypatch.setattr(run, "_read", fail)
    assert run.overview() == {"state":"ready","completed":1,"total":1}
    with closing(run.connect(True)) as db, db:
        db.execute("UPDATE run SET state='complete'")
    with pytest.raises(ValueError, match="boundaries"):
        run.overview()
