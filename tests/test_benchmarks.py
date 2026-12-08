import pytest
from cvplay.benchmark_games import SPLIT_SEEDS, TimingPlatformer, ResourceWorkshop
from cvplay.benchmarks import evaluate_frozen
from cvplay.core import Action


def test_split_seeds_disjoint():
    sets = [set(values) for values in SPLIT_SEEDS.values()]
    assert len(set.union(*sets)) == sum(map(len, sets))


@pytest.mark.parametrize("factory", [TimingPlatformer, ResourceWorkshop])
def test_reset_determinism_and_authorization(factory):
    env = factory()
    for seed in SPLIT_SEEDS["holdout"][:2]:
        env.reset(seed)
        first = env.observe().digest
        outcomes = [env.act(Action("a"))]
        env.reset(seed)
        assert env.observe().digest == first
        assert env.act(Action("a")) == outcomes[0]
        with pytest.raises(ValueError):
            env.act(Action("z"))
    env.close()


@pytest.mark.parametrize("game", ["platformer", "workshop", "tictactoe"])
def test_empty_benchmark_paired_and_no_promotion(game):
    report = evaluate_frozen(game, [], max_steps=2)
    assert report["baseline"] == report["candidate"]
    assert report["baseline"]["episodes"] == 8
    assert report["candidate"]["http_requests"] == 0
    assert report["random_baseline"]["http_requests"] == 0
    assert report["random_baseline"]["mean_steps"] > 0
    assert report["baseline"]["native_reward_episodes"] == 0
    assert report["promotion"] is False
    assert report["recordings_retained"] is False
    assert [row["seed"] for row in report["results"]["candidate"]] == list(SPLIT_SEEDS["holdout"])


def test_platformer_and_workshop_split_variation():
    for factory in (TimingPlatformer, ResourceWorkshop):
        env = factory()
        observations = []
        for seeds in SPLIT_SEEDS.values():
            frames = set()
            for seed in seeds:
                env.reset(seed)
                frames.add(env.observe().digest)
            observations.append(frames)
        assert not observations[0] & observations[2]
        env.close()


def test_training_split_not_accepted_for_evaluation():
    with pytest.raises(ValueError):
        evaluate_frozen("platformer", [], split="train")


def test_platformer_oracle_solves_every_split():
    # Simulator state is accessed only here, never by the learner.
    env = TimingPlatformer()
    for seeds in SPLIT_SEEDS.values():
        for seed in seeds:
            env.reset(seed)
            keys = {move: key for key, move in env.controls.items()}
            for _ in range(40):
                move = "jump" if env.position + 1 in env.gaps and env.air == 0 else "forward"
                outcome = env.act(Action(keys[move]))
                if outcome.terminal:
                    break
            assert outcome.terminal and outcome.reward == 1


def test_workshop_oracle_solves_every_split():
    env = ResourceWorkshop()
    for seeds in SPLIT_SEEDS.values():
        for seed in seeds:
            env.reset(seed)
            keys = {move: key for key, move in env.controls.items()}
            for _ in range(env.limit):
                move = "ore" if env.ore < env.cost else "fuel" if not env.fuel else "build"
                outcome = env.act(Action(keys[move]))
                if outcome.terminal:
                    break
            assert outcome.terminal and outcome.reward == 1


def test_reserved_training_uses_only_train_and_development(tmp_path):
    from cvplay.benchmarks import train_reserved
    root = tmp_path / "new"
    report = train_reserved("workshop", root, max_steps=1)
    assert report["training_seeds"] == list(SPLIT_SEEDS["train"])
    assert report["evaluation_seeds"] == list(SPLIT_SEEDS["development"])
    assert not report["holdout_evaluated"]
    with pytest.raises(FileExistsError):
        train_reserved("workshop", root, max_steps=1)
