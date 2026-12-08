import pytest
from cvplay.algorithms import ALGORITHMS, algorithm_spec, create_algorithm, exploration_algorithm
from cvplay.demo import ExplorationModel, ActionExplorationModel, DemoGame
from cvplay.discovery import AdaptiveActionModel, RelativeActionModel
from cvplay.credit import CreditPolicy


@pytest.mark.parametrize("identifier,cls", [
    ("key-v1", ExplorationModel), ("finite-v1", ActionExplorationModel),
    ("adaptive-v1", AdaptiveActionModel), ("relative-v1", RelativeActionModel),
])
def test_existing_explorer_factories(identifier, cls):
    first, second = create_algorithm(identifier), create_algorithm(identifier)
    assert type(first) is cls and type(second) is cls and first is not second
    assert algorithm_spec(identifier).identifier == identifier


def test_credit_factory_reproducibility():
    game = DemoGame()
    try:
        game.reset(7)
        obs = game.observe()
        a = create_algorithm("credit-v1", values={}, seed=11, training=True)
        b = create_algorithm("credit-v1", values={}, seed=11, training=True)
        assert isinstance(a, CreditPolicy)
        assert a.decide(obs, game.allowed_keys, [], "") == b.decide(obs, game.allowed_keys, [], "")
    finally:
        game.close()


def test_registry_fails_closed():
    with pytest.raises(TypeError):
        ALGORITHMS["unknown"] = None
    for name in ("adaptive", "adaptive-v2", "os.system", None, []):
        with pytest.raises(ValueError):
            create_algorithm(name)
    with pytest.raises(ValueError):
        create_algorithm("finite-v1", seed=1)
    with pytest.raises(ValueError):
        create_algorithm("credit-v1", values={}, seed=True)
    with pytest.raises(ValueError):
        create_algorithm("credit-v1", values={})
    with pytest.raises(ValueError):
        exploration_algorithm("adaptive", extended=False)
    assert exploration_algorithm("finite", extended=False) == "key-v1"
    assert exploration_algorithm("relative", extended=True) == "relative-v1"


@pytest.mark.parametrize("name", ["finite", "adaptive", "relative"])
def test_extended_legacy_names(name):
    policy = create_algorithm(exploration_algorithm(name, extended=True))
    assert callable(policy.decide_action)
    assert callable(policy.observe_action_outcome)


def test_invalid_credit_values():
    with pytest.raises(ValueError):
        create_algorithm("credit-v1", values=[], seed=1)
