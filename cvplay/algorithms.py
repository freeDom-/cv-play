"""Trusted versioned learning algorithms. The engine retains action authority."""
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol

from .actions import ActionCapabilities, ExtendedAction
from .core import Action, Decision, Observation, Outcome


class LearningAlgorithm(Protocol):
    def decide(self, obs: Observation, allowed_keys: tuple[str, ...],
               history: list[dict], goal: str) -> Decision: ...

    def observe_outcome(self, obs: Observation, action: Action | ExtendedAction,
                        outcome: Outcome, reward_source: str) -> None: ...


class ExtendedLearningAlgorithm(LearningAlgorithm, Protocol):
    def decide_action(self, obs: Observation, capabilities: ActionCapabilities,
                      history: list[dict], goal: str) -> Decision: ...

    def observe_action_outcome(self, obs: Observation, action: ExtendedAction,
                               outcome: Outcome, reward_source: str) -> None: ...


@dataclass(frozen=True)
class AlgorithmSpec:
    identifier: str
    extended: bool
    persistent_exploration: bool = False
    trajectory: bool = False


ALGORITHMS = MappingProxyType({
    "key-v1": AlgorithmSpec("key-v1", False),
    "finite-v1": AlgorithmSpec("finite-v1", True),
    "adaptive-v1": AlgorithmSpec("adaptive-v1", True, True),
    "relative-v1": AlgorithmSpec("relative-v1", True, True),
    "credit-v1": AlgorithmSpec("credit-v1", True, trajectory=True),
    "neural-v1": AlgorithmSpec("neural-v1", False),
    "actor-critic-v1": AlgorithmSpec("actor-critic-v1", True),
})


def algorithm_spec(identifier: str) -> AlgorithmSpec:
    if not isinstance(identifier, str) or identifier not in ALGORITHMS:
        raise ValueError("Unknown learning algorithm version")
    return ALGORITHMS[identifier]


def create_algorithm(identifier: str, **options) -> LearningAlgorithm:
    spec = algorithm_spec(identifier)
    if spec.trajectory:
        if set(options) not in ({"values", "seed"}, {"values", "seed", "training"}):
            raise ValueError("Credit algorithm requires values and seed")
        if (not isinstance(options["values"], Mapping) or type(options["seed"]) is not int
                or type(options.get("training", False)) is not bool):
            raise ValueError("Invalid credit algorithm options")
        from .credit import CreditPolicy
        return CreditPolicy(**options)
    if identifier == "actor-critic-v1":
        if set(options) not in ({"capabilities","seed"},{"capabilities","seed","device"}):
            raise ValueError("Actor algorithm requires capabilities and seed")
        try:
            from .actor_critic import ActorCriticPolicy
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                raise ValueError("Install cv-play[neural] to enable actor-critic") from None
            raise
        return ActorCriticPolicy(**options)
    if identifier == "neural-v1":
        if set(options) not in ({"keys","seed"},{"keys","seed","device"}):
            raise ValueError("Neural algorithm requires keys and seed")
        try:
            from .neural import NeuralPolicy
        except ModuleNotFoundError as exc:
            if exc.name == "torch":
                raise ValueError("Install cv-play[neural] to enable neural learning") from None
            raise
        return NeuralPolicy(**options)
    if options:
        raise ValueError("Unexpected exploration algorithm options")
    if identifier == "key-v1":
        from .demo import ExplorationModel
        return ExplorationModel()
    if identifier == "finite-v1":
        from .demo import ActionExplorationModel
        return ActionExplorationModel()
    from .discovery import AdaptiveActionModel, RelativeActionModel
    if identifier == "relative-v1":
        return RelativeActionModel()
    if identifier == "adaptive-v1":
        return AdaptiveActionModel()
    raise ValueError("No factory for learning algorithm version")


def exploration_algorithm(explorer: str, *, extended: bool) -> str:
    if explorer not in ("finite", "adaptive", "relative") or type(extended) is not bool:
        raise ValueError("Invalid exploration algorithm selection")
    if not extended:
        if explorer != "finite":
            raise ValueError("Extended-action explorer requires extended capabilities")
        return "key-v1"
    return explorer + "-v1"
