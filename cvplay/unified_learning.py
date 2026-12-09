"""Durable development-selected learning and fresh public qualification.

A bounded pilot compares trusted learners; a larger-budget retraining round
is allocated only to its development-selected strategy. No holdout feedback
enters either decision. Completed game boundaries are durable, and all
training/development results must reproduce before any holdout access.
"""
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from .qualification_v2 import (
    GAMES, scope as comparison_scope, _fit, _evaluate, _rank, _frames,
    _training_frames, _pass,
)
from .storage import canonical

CLASSICAL = ("adaptive-v1", "relative-v1", "credit-v1", "novelty-v1",
             "relational-v1", "relational-transfer-v1")
NEURAL = ("dqn-v1", "dqn-nstep-v1", "actor-critic-v1")
SEEDS = {split: tuple(range(offset + 20_000, offset + 20_006))
         for split, offset in (("train", 0), ("development", 100_000_000),
                               ("holdout", 200_000_000))}
MAX_REPORT = 2 * 1024 * 1024


def scope(games, episodes, steps, repetitions, neural):
    if (type(neural) is not bool or type(episodes) is not int or not 2 <= episodes <= 8
            or type(steps) is not int or not 4 <= steps <= 40):
        raise ValueError("Invalid unified learning budget")
    spec = comparison_scope(games, CLASSICAL + (NEURAL if neural else ()),
                            episodes, steps, repetitions)
    spec.update(schema_version=3, neural=neural, pilot_steps=max(2, steps // 2),
                refine_episodes=episodes * 2,
                seeds={name: list(seeds[:2 * repetitions]) for name, seeds in SEEDS.items()})
    return spec


def _round(game, algorithm, spec, *, pilot):
    training = dict(spec, steps=spec["pilot_steps"] if pilot else spec["steps"],
                    episodes=spec["episodes"] if pilot else spec["refine_episodes"])
    reports, policies = [], []
    for repetition in range(spec["repetitions"]):
        frozen, row = _fit(game, algorithm, training, repetition)
        if frozen is None:
            reports.append(row)
            continue
        dev = _evaluate(game, frozen, spec, repetition, "development")
        reports.append(dict(row, development=dev))
        policies.append(frozen)
    return reports, policies


def _trained(rounds):
    return [run for rows in rounds for run in rows if run["status"] == "trained"]


def _apply_overlap(rounds):
    runs = _trained(rounds)
    training_frames = {frame for run in runs for frame in _training_frames(run)}
    for run in runs:
        overlap = len(training_frames & _frames(run["development"]))
        run.update(train_development_overlap=overlap,
                   development_pass=overlap == 0 and _pass(run["development"]))
    return training_frames | {frame for run in runs for frame in _frames(run["development"])}


def build_game(game, spec):
    pilot, policies = {}, {}
    for algorithm in spec["algorithms"]:
        pilot[algorithm], policies[algorithm] = _round(game, algorithm, spec, pilot=True)
    _apply_overlap(pilot.values())
    eligible = [a for a in spec["algorithms"] if len(policies[a]) == spec["repetitions"]]
    if not eligible:
        raise ValueError("No supported unified learner")
    winner = max(eligible, key=lambda a: _rank(pilot[a]))
    pilot_rank = list(_rank(pilot[winner]))
    refine = []
    selected_round = "pilot"
    selected_policies = policies[winner]
    if not all(row["development_pass"] for row in pilot[winner]):
        refine, refined = _round(game, winner, spec, pilot=False)
        if len(refined) != spec["repetitions"]:
            raise ValueError("Previously supported learner became unsupported")
        _apply_overlap([*pilot.values(), refine])
        if _rank(refine) > _rank(pilot[winner]):
            selected_round, selected_policies = "refine", refined
    record = dict(pilot=pilot, pilot_winner=winner, pilot_rank_before_refine=pilot_rank,
                  refine=refine, selected_round=selected_round, promotion=False)
    return record, selected_policies


def selected_runs(record):
    return record["refine"] if record["selected_round"] == "refine" else record["pilot"][record["pilot_winner"]]


def evaluate_game(game, record, policies, spec):
    if len(policies) != spec["repetitions"]:
        raise ValueError("Frozen unified repetition count differs")
    seen = _apply_overlap([*record["pilot"].values(), record["refine"]])
    rows = []
    for repetition, frozen in enumerate(policies):
        report = _evaluate(game, frozen, spec, repetition, "holdout")
        overlap = len(seen & _frames(report))
        passed = selected_runs(record)[repetition]["development_pass"]
        rows.append(dict(holdout=report, holdout_initial_frame_overlap=overlap,
                         development_pass=passed, qualified=passed and overlap == 0 and _pass(report)))
    return dict(repetitions=rows, qualified=bool(rows) and all(row["qualified"] for row in rows),
                promotion=False)


def _encode(value):
    data = canonical(value)
    if len(data.encode()) > MAX_REPORT:
        raise ValueError("Unified learning report exceeds budget")
    return data


def _decode(data):
    if not isinstance(data, str) or len(data.encode()) > MAX_REPORT:
        raise ValueError("Missing or oversized unified learning report")
    value = json.loads(data)
    if canonical(value) != data:
        raise ValueError("Noncanonical unified learning report")
    return value


def _summary(record, holdout):
    rows = selected_runs(record)
    trained = _trained([*record["pilot"].values(), record["refine"]])
    return dict(algorithm=record["pilot_winner"], selected_round=record["selected_round"],
                development_passes=sum(r["development_pass"] for r in rows),
                development=[r["development"]["summary"]["candidate"] for r in rows],
                training_actions=sum(r["steps"] for run in trained for r in run["training"]),
                source_actions=sum(r["steps"] for run in trained
                    for r in ((run.get("relational", {}).get("source") or {}).get("training", []))),
                qualified=None if holdout is None else holdout["qualified"],
                holdout=None if holdout is None else [r["holdout"]["summary"] for r in holdout["repetitions"]])


class UnifiedRun:
    """One explicit game-training boundary per advance; one authorized holdout.

    Interrupted claims fail closed rather than silently repeating experiments.
    Completed game boundaries survive restarts. No native desktop input,
    model calls, arbitrary code, or cross-profile policy promotion.
    """
    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / "unified.sqlite3"

    def connect(self, write=False):
        if (not self.root.is_dir() or self.root.is_symlink() or
                not self.path.is_file() or self.path.is_symlink()):
            raise ValueError("Expected existing dedicated unified learning run")
        db = sqlite3.connect(self.path.resolve().as_uri() + ("?mode=rw" if write else "?mode=ro"),
                             uri=True, timeout=10)
        if not write:
            db.execute("PRAGMA query_only=ON")
        return db

    @classmethod
    def create(cls, root, *, games=tuple(GAMES), episodes=2, steps=24, repetitions=2, neural=False):
        spec = scope(games, episodes, steps, repetitions, neural)
        run = cls(root)
        run.root.mkdir(parents=True, exist_ok=False)
        with closing(sqlite3.connect(run.path)) as db, db:
            db.execute("CREATE TABLE run (id INTEGER PRIMARY KEY CHECK(id=1), spec TEXT NOT NULL, state TEXT NOT NULL, error TEXT)")
            db.execute("CREATE TABLE games (name TEXT PRIMARY KEY, training TEXT NOT NULL, holdout TEXT)")
            db.execute("INSERT INTO run VALUES (1,?,'created',NULL)", (_encode(spec),))
        return run

    def _metadata(self, db):
        row = db.execute("""SELECT CASE WHEN length(CAST(spec AS BLOB))<=? THEN spec END,
                         CASE WHEN length(state)<=32 THEN state END,
                         CASE WHEN length(error)<=64 THEN error END FROM run WHERE id=1""",
                         (MAX_REPORT,)).fetchone()
        if row is None:
            raise ValueError("Unified learning run missing")
        spec, state, error = _decode(row[0]), row[1], row[2]
        names = spec.get("games") if isinstance(spec, dict) else None
        if (not isinstance(spec, dict) or spec.get("schema_version") != 3
                or type(names) is not list or not 1 <= len(names) <= len(GAMES)
                or any(type(name) is not str or name not in GAMES for name in names)
                or len(set(names)) != len(names)
                or state not in ("created", "running-training", "ready", "running-holdout", "complete", "failed")):
            raise ValueError("Invalid unified run metadata")
        return spec, state, error

    def overview(self):
        """Compact listing without decoding historical per-game evidence."""
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            spec, state, _ = self._metadata(db)
            rows = db.execute("SELECT name,holdout IS NOT NULL FROM games LIMIT ?",
                              (len(GAMES) + 1,)).fetchall()
            self._check_boundaries(spec, state, rows)
        return dict(state=state, completed=len(rows), total=len(spec["games"]))

    @staticmethod
    def _check_boundaries(spec, state, rows):
        names = spec["games"]
        if (len(rows) > len(names) or any(name not in names for name, _ in rows)
                or (state in ("ready", "running-holdout", "complete") and len(rows) != len(names))
                or (state in ("created", "running-training") and len(rows) >= len(names))
                or any(bool(present) != (state == "complete") for _, present in rows)):
            raise ValueError("Unified game boundaries differ")

    def _read(self, db):
        spec, state, error = self._metadata(db)
        rows = db.execute("""SELECT name,CASE WHEN length(CAST(training AS BLOB))<=? THEN training END,
                             CASE WHEN length(CAST(holdout AS BLOB))<=? THEN holdout END, holdout IS NOT NULL
                             FROM games LIMIT ?""", (MAX_REPORT, MAX_REPORT, len(GAMES) + 1)).fetchall()
        self._check_boundaries(spec, state, [(name, present) for name, _, _, present in rows])
        if len(rows) > len(GAMES) or any(row[0] not in spec["games"] for row in rows):
            raise ValueError("Unexpected unified game report")
        games = {name: (_decode(training), _decode(holdout) if present else None)
                 for name, training, holdout, present in rows}
        return spec, state, error, games

    def status(self):
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            spec, state, error, games = self._read(db)
        return dict(spec=spec, state=state, error=error, completed=len(games),
                    total=len(spec["games"]), games={name: _summary(*games[name])
                        for name in spec["games"] if name in games},
                    qualified_games=sum(bool(holdout and holdout["qualified"])
                                        for _, holdout in games.values()) if state == "complete" else None,
                    holdout_evaluated=state == "complete", promotion=False)

    def detail(self, game):
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            _, _, _, games = self._read(db)
        if game not in games:
            raise ValueError("No completed game report")
        training, holdout = games[game]
        return dict(game=game, training=training, holdout=holdout, promotion=False)

    def advance(self, *, holdout=False):
        if type(holdout) is not bool:
            raise ValueError("Explicit holdout authorization required")
        with closing(self.connect(True)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            spec, state, _, games = self._read(db)
            if spec != scope(spec["games"], spec["episodes"], spec["steps"],
                             spec["repetitions"], spec["neural"]):
                raise ValueError("Unified scope or runtime differs")
            if holdout:
                if state != "ready" or set(games) != set(spec["games"]) or any(h is not None for _, h in games.values()):
                    raise ValueError("Holdout requires all completed development reports")
                claim = "running-holdout"
            else:
                if state != "created" or any(h is not None for _, h in games.values()):
                    raise ValueError("Training phase unavailable")
                game = next((name for name in spec["games"] if name not in games), None)
                if game is None:
                    raise ValueError("No pending training game")
                claim = "running-training"
            db.execute("UPDATE run SET state=?,error=NULL WHERE id=1", (claim,))
        try:
            if holdout:
                verified = {}
                # Reproduce EVERY game's evidence before touching ANY holdout.
                for name in spec["games"]:
                    record, policies = build_game(name, spec)
                    if canonical(record) != canonical(games[name][0]):
                        raise ValueError("Unified training/development evidence differs")
                    verified[name] = (record, policies)
                results = {name: _encode(evaluate_game(name, *verified[name], spec))
                           for name in spec["games"]}
                with closing(self.connect(True)) as db, db:
                    db.execute("BEGIN IMMEDIATE")
                    if db.execute("SELECT state FROM run WHERE id=1").fetchone() != (claim,):
                        raise RuntimeError("Unified claim lost")
                    for name, result in results.items():
                        if db.execute("UPDATE games SET holdout=? WHERE name=? AND holdout IS NULL",
                                      (result, name)).rowcount != 1:
                            raise RuntimeError("Unified game claim lost")
                    db.execute("UPDATE run SET state='complete' WHERE id=1")
            else:
                record, _ = build_game(game, spec)
                data = _encode(record)
                with closing(self.connect(True)) as db, db:
                    db.execute("BEGIN IMMEDIATE")
                    if db.execute("SELECT state FROM run WHERE id=1").fetchone() != (claim,):
                        raise RuntimeError("Unified claim lost")
                    db.execute("INSERT INTO games VALUES (?,?,NULL)", (game, data))
                    next_state = "ready" if len(games) + 1 == len(spec["games"]) else "created"
                    db.execute("UPDATE run SET state=? WHERE id=1", (next_state,))
        except BaseException as exc:
            with closing(self.connect(True)) as db, db:
                db.execute("UPDATE run SET state='failed',error=? WHERE id=1 AND state=?",
                           (type(exc).__name__, claim))
            raise
        return self.status()
