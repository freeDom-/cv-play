"""Read-only, same-scope comparison of two explicit offline Tic-Tac-Toe policies."""

from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType

from .benchmark_games import SPLIT_SEEDS
from .checkpoints import CheckpointStore, MAX_PAYLOAD, _AuditProfile
from .credit import CreditPolicy, DIGEST, MAX_STEPS
from .qualification_v2 import _run
from .storage import Profile, canonical
from .tictactoe import TicTacToe

_GAME = "tictactoe"
# TicTacToe._finish() emits these native final-step game outcomes. Invalid
# earlier actions can reduce the total even in an episode that ends in a win.
_TERMINAL = {-1: "loss", 0: "draw", 1: "goal"}
_ORDER = {"loss": 0, "draw": 1, "goal": 2}


def _digest(obj):
    return sha256(canonical(obj).encode("utf-8")).hexdigest()


def _evaluate(root, factory, goal, values, seed, steps):
    report, recorded, _ = _run(factory, goal, Profile(root), seed, steps,
                                model=CreditPolicy(values, seed), transitions=True)
    trajectory = [[sha256(step.before).hexdigest(), step.action, sha256(step.after).hexdigest(),
                   step.reward, step.reward_source, step.terminal] for step in recorded]
    outcome = "censored"
    if report["terminal"]:
        reward = recorded[-1].reward if recorded else None
        outcome = _TERMINAL.get(reward, "unknown_goal") if type(reward) in (int, float) else "unknown_goal"
    return dict(seed=seed, initial_frame=report["initial_frame"], trajectory_sha256=_digest(trajectory),
                steps=report["steps"], stop=report["stop_reason"], native_return=report["reward"],
                terminal=report["terminal"], outcome=outcome,
                final_native_reward=recorded[-1].reward if recorded and report["terminal"] else None)


def _classify(pairs):
    incomplete, regressions, gains = [], [], []
    for pair in pairs:
        old, new = (pair[arm]["outcome"] for arm in ("incumbent", "challenger"))
        if old not in _ORDER or new not in _ORDER:
            incomplete.append(pair["seed"])
            continue
        if _ORDER[new] < _ORDER[old]:
            regressions.append(pair["seed"])
        if old != "goal" and new == "goal":
            gains.append(pair["seed"])
    comparison = ("incomplete" if incomplete else "regressed" if regressions else
                  "observed_goal_gain_without_regression" if gains else "no_observed_goal_gain")
    return dict(comparison=comparison, incomplete_seeds=incomplete, regressed_seeds=regressions,
                goal_gain_seeds=gains)


_CHECKED_ARTIFACT = """
    SELECT CASE WHEN typeof(payload)='text' AND typeof(bytes)='integer'
                AND bytes BETWEEN 1 AND ? AND length(CAST(payload AS BLOB))=bytes
                THEN {column} END
      FROM checkpoints WHERE id COLLATE BINARY=? LIMIT 2
"""


def _artifact_column(db, ident, column):
    # Both callers choose a fixed projection; caller-provided identity is a
    # bound SQL argument, and selecting it does not read other registry rows.
    rows = db.execute(_CHECKED_ARTIFACT.format(column=column), (MAX_PAYLOAD, ident)).fetchall()
    if len(rows) != 1 or rows[0][0] is None:
        raise ValueError("Invalid pinned checkpoint size, identity or payload type")
    return rows[0][0]


def _frozen_pair(store, ids):
    with closing(store.connect()) as db:
        db.execute("BEGIN")
        # In a standard UTF-8 registry SQLite's physical TEXT-byte count is
        # the same encoding the checkpoint format uses for its digest and size.
        if db.execute("PRAGMA encoding").fetchone() != ("UTF-8",):
            raise ValueError("Expected standard UTF-8 checkpoint registry")
        sizes = [_artifact_column(db, ident, "bytes") for ident in ids.values()]
        if sum(sizes) > 2 * MAX_PAYLOAD:
            raise ValueError("Frozen checkpoint pair exceeds byte budget")
        return {arm: (ident, *store._decode(ident, _artifact_column(db, ident, "payload")))
                for arm, ident in ids.items()}


def compare_checkpoints(path, game, incumbent, challenger, *, split, steps):
    """Report observed outcomes without changing either training or selection."""
    if (game != _GAME or split not in ("development", "holdout") or
            type(steps) is not int or not 1 <= steps <= MAX_STEPS or
            any(type(value) is not str or not DIGEST.fullmatch(value) for value in (incumbent, challenger))
            or incumbent == challenger):
        raise ValueError("Expected distinct pinned Tic-Tac-Toe checkpoints and a fixed budget")
    store = CheckpointStore(_AuditProfile(path), game, read_only=True)
    frozen = _frozen_pair(store, {"incumbent": incumbent, "challenger": challenger})
    factory, goal = TicTacToe, "Achieve a positive outcome"
    pairs = []
    with TemporaryDirectory(prefix="cv-play-checkpoint-compare-") as directory:
        for index, seed in enumerate(SPLIT_SEEDS[split]):
            order = tuple(frozen)
            if index % 2:
                order = tuple(reversed(order))
            rows = {}
            for arm in order:
                with TemporaryDirectory(prefix=f"{index}-{arm}-", dir=directory) as run:
                    rows[arm] = _evaluate(Path(run), factory, goal, MappingProxyType(frozen[arm][2]), seed, steps)
            first, second = (rows[arm]["initial_frame"] for arm in frozen)
            if not isinstance(first, str) or not DIGEST.fullmatch(first) or first != second:
                raise ValueError("Checkpoint paired initial frames differ")
            pairs.append(dict(seed=seed, incumbent=rows["incumbent"], challenger=rows["challenger"]))
    return dict(schema_version=1, game=game, split=split, max_steps=steps,
                outcome_contract="tictactoe-terminal-native-v1", scope_sha256=_digest(store.scope),
                policies={arm: dict(checkpoint=ident, revision=revision)
                          for arm, (ident, revision, _) in frozen.items()},
                pairs=pairs, distinct_initial_frames=len({pair["incumbent"]["initial_frame"] for pair in pairs}),
                start_novelty_checked=False, original_training_provenance_verified=False,
                evaluation_recordings_retained=False, promotion=False,
                **_classify(pairs))
