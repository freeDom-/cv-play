import pytest
from cvplay.qualification_v2 import (CLASSICAL, GAMES, KIND, SEEDS, OpeningBoard,
                                    train_comparison, evaluate_comparison, scope)
from cvplay.reasoning_artifacts import ReasoningArtifacts


def test_new_board_split_openings_are_legal_and_disjoint():
    frames = {}
    for split, seeds in SEEDS.items():
        frames[split] = set()
        for seed in seeds:
            env = OpeningBoard()
            env.reset(seed)
            assert env.board.count("X") == env.board.count("O") == 1
            assert not env.terminal
            frames[split].add(env.observe().digest)
    assert not frames["train"] & frames["development"]
    assert not frames["train"] & frames["holdout"]
    assert not frames["development"] & frames["holdout"]


def test_repeat_comparison_and_heldout_access(tmp_path, monkeypatch):
    factory = GAMES["racing"][0]
    reset = factory.reset
    seen = []
    def traced(self, seed):
        seen.append(seed)
        return reset(self, seed)
    monkeypatch.setattr(factory, "reset", traced)
    root = tmp_path / "comparison"
    trained = train_comparison(root, games=("racing",), episodes=2, steps=2, repetitions=2)
    assert not set(seen) & set(SEEDS["holdout"])
    assert not trained["holdout_evaluated"]
    row = trained["games"]["racing"]
    assert tuple(row["algorithms"]) == CLASSICAL
    assert row["selected"] in CLASSICAL
    for runs in row["algorithms"].values():
        assert len(runs) == 2
        for i, run in enumerate(runs):
            assert [r["seed"] for r in run["training"]] == list(SEEDS["train"][2*i:2*i+2])
            assert all(r["steps"] <= 2 and r["unique_frames"] >= 1 for r in run["training"])
            assert "abstention_rate" in run["development"]["summary"]["candidate"]
    seen.clear()
    result = evaluate_comparison(root, trained["artifact"])
    assert result["holdout_evaluated"] and not result["promotion"]
    assert set(SEEDS["holdout"][:4]) <= set(seen)
    assert not set(SEEDS["holdout"][4:]) & set(seen)
    assert result["games"]["racing"]["selected"] == row["selected"]


def test_tampered_training_fails_before_holdout(tmp_path, monkeypatch):
    root = tmp_path / "comparison"
    trained = train_comparison(root, games=("racing", "rpg"), algorithms=("credit-v1",),
                               episodes=2, steps=1, repetitions=1)
    store = ReasoningArtifacts(root)
    payload = store.load(KIND, trained["artifact"])
    payload["games"]["rpg"]["algorithms"]["credit-v1"][0]["policy_sha256"] = "0"*64
    ident = store.save(KIND, payload)
    factory = GAMES["racing"][0]
    reset = factory.reset
    seen = []
    def traced(self, seed):
        seen.append(seed)
        return reset(self, seed)
    monkeypatch.setattr(factory, "reset", traced)
    with pytest.raises(ValueError, match="evidence differs"):
        evaluate_comparison(root, ident)
    assert not set(seen) & set(SEEDS["holdout"])


@pytest.mark.parametrize("episodes,steps,repetitions", [(True,2,1),(2,0,1),(2,2,4)])
def test_comparison_bounds(episodes,steps,repetitions):
    with pytest.raises(ValueError):
        scope(("board",), CLASSICAL, episodes, steps, repetitions)


def test_neural_comparison_smoke(tmp_path):
    torch = pytest.importorskip("torch")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        root = tmp_path / "comparison"
        trained = train_comparison(root, games=("racing", "board"),
                                   algorithms=("dqn-v1", "actor-critic-v1"),
                                   episodes=2, steps=2, repetitions=1)
        assert trained["games"]["board"]["algorithms"]["dqn-v1"][0]["status"] == "unsupported"
        assert trained["games"]["racing"]["algorithms"]["dqn-v1"][0]["updates"] == 2
        result = evaluate_comparison(root, trained["artifact"])
        assert result["total_games"] == 2 and not result["promotion"]
    finally:
        torch.set_num_threads(previous)


def test_all_repetition_training_overlap_blocks_development(tmp_path, monkeypatch):
    from cvplay import qualification_v2 as comparison
    real = comparison._evaluate
    # Deliberately alias one development frame to a training frame in the
    # other repeat, without changing episode execution or native returns.
    factory = GAMES["racing"][0]
    env = factory()
    env.reset(SEEDS["train"][2])
    digest = env.observe().digest
    env.close()
    def overlap(name, frozen, spec, repetition, split):
        result = real(name, frozen, spec, repetition, split)
        if repetition == 0 and split == "development":
            for rows in result["results"].values():
                rows[0]["initial_frame"] = digest
        return result
    monkeypatch.setattr(comparison, "_evaluate", overlap)
    trained = train_comparison(tmp_path / "comparison", games=("racing",),
                               algorithms=("credit-v1",), episodes=2, steps=1, repetitions=2)
    first = trained["games"]["racing"]["algorithms"]["credit-v1"][0]
    assert first["train_development_overlap"] == 1
    assert not first["development_pass"]


def test_scope_missing_fields_rejected_without_training(tmp_path):
    root = tmp_path / "comparison"
    root.mkdir()
    ident = ReasoningArtifacts(root).save(KIND, dict(scope={}, games={},
                                                   holdout_evaluated=False, promotion=False))
    with pytest.raises(ValueError, match="scope differs"):
        evaluate_comparison(root, ident)
