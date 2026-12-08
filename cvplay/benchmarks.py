"""Paired, read-only evaluation of frozen skill policies on reserved seeds."""
from dataclasses import asdict
from tempfile import TemporaryDirectory
from pathlib import Path
import time

from .actions import capabilities_for
from .benchmark_games import SPLIT_SEEDS, TimingPlatformer, ResourceWorkshop
from .core import Skill
from .engine import run_episode
from .storage import Profile
from .tictactoe import TicTacToe

BENCHMARKS = {
    "tictactoe": (TicTacToe, "Achieve a positive outcome"),
    "platformer": (TimingPlatformer, "Reach the flag"),
    "workshop": (ResourceWorkshop, "Complete the visible objective"),
}


def evaluate_frozen(game, skills, *, split="holdout", max_steps=40):
    """No learning, model requests or promotion; temporary recordings only.

    Compare the frozen policy against an empty-policy baseline. The split is
    public and repeatable, not proof of unseen data. Initial frame overlap
    across splits is reported rather than silently treated as generalization.
    """
    if game not in BENCHMARKS or split not in ("development", "holdout"):
        raise ValueError("Unknown benchmark or evaluation split")
    if type(max_steps) is not int or not 1 <= max_steps <= 100:
        raise ValueError("Invalid benchmark step budget")
    if not isinstance(skills, (tuple, list)) or len(skills) > 100:
        raise ValueError("Invalid frozen skill catalog")
    frozen = [Skill.parse(s.to_dict()) for s in skills]
    factory, goal = BENCHMARKS[game]
    caps = capabilities_for(factory)
    for skill in frozen:
        caps.authorize(skill.action)

    def initial(seed):
        env = factory()
        try:
            env.reset(seed)
            return env.observe().digest
        finally:
            env.close()

    training = {initial(seed) for seed in SPLIT_SEEDS["train"]}
    development = {initial(seed) for seed in SPLIT_SEEDS["development"]}
    held_out = {initial(seed) for seed in SPLIT_SEEDS["holdout"]}
    results = {"baseline": [], "candidate": []}
    started = time.monotonic()
    with TemporaryDirectory(prefix="cv-play-benchmark-") as root:
        scratch = Profile(Path(root))
        for index, seed in enumerate(SPLIT_SEEDS[split]):
            for arm in (("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")):
                env = factory()
                try:
                    env.reset(seed)
                except BaseException:
                    env.close()
                    raise
                result = run_episode(env, scratch, None, goal, skills=frozen if arm == "candidate" else [],
                                     mode="benchmark", max_steps=max_steps, expected_capabilities=caps)
                row = asdict(result)
                del row["session"]  # Ephemeral recordings; don't advertise invalid session IDs.
                row["seed"] = seed
                results[arm].append(row)
            if results["baseline"][-1]["initial_frame"] != results["candidate"][-1]["initial_frame"]:
                raise RuntimeError("Paired reset observations differ")
    def summarize(rows):
        known = all(row["unknown_rewards"] == 0 for row in rows)
        return dict(episodes=len(rows),
                    mean_reward=sum(row["reward"] or 0 for row in rows)/len(rows) if known else None,
                    terminal_rate=sum(row["terminal"] for row in rows)/len(rows),
                    mean_steps=sum(row["steps"] for row in rows)/len(rows),
                    model_calls=sum(row["model_calls"] for row in rows),
                    http_requests=sum(row["http_requests"] for row in rows),
                    known_rewards=known)
    return dict(schema_version=1, game=game, split=split, seeds=list(SPLIT_SEEDS[split]),
                max_steps=max_steps, candidate_skills=len(frozen), results=results,
                baseline=summarize(results["baseline"]), candidate=summarize(results["candidate"]),
                initial_frame_overlap=dict(train_development=len(training & development),
                                           train_holdout=len(training & held_out),
                                           development_holdout=len(development & held_out)),
                elapsed_seconds=round(time.monotonic()-started, 3),
                promotion=False, recordings_retained=False)
