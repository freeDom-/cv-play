"""Benchmark-gated selection of frozen declarative, plan and approved-tool policies."""
from contextlib import closing
import json
import time
import uuid

from .actions import capabilities_for
from .action_tools import ACTION_CONTRACT, KEY_CONTRACT, ApprovedActionTool
from .core import Skill
from .engine import EVALUATION_SEEDS, run_episode
from .plans import Plan
from .hierarchy import Hierarchy, MAX_EXECUTED_STEPS
from .storage import canonical
from .tools import ApprovedTool, ToolRegistry

MAX_CANDIDATES = 16


def declarative(profile):
    version, skills = profile.champion()
    return dict(kind="skills", version=version, skills=[s.to_dict() for s in skills])


def _tool(registry, runtime, caps, ident):
    if runtime is None:
        raise ValueError("Selected tool requires its immutable runtime image")
    expected = ACTION_CONTRACT if caps.extended else KEY_CONTRACT
    if registry.contract(ident) != expected:
        raise ValueError("Tool contract does not match reference environment scope")
    return (ApprovedActionTool(registry, ident, runtime, caps) if caps.extended
            else ApprovedTool(registry, ident, runtime))


def materialize(raw, registry, runtime, caps):
    if not isinstance(raw, dict):
        raise ValueError("Invalid frozen policy")
    kind = raw.get("kind")
    if kind == "skills" and set(raw) == {"kind", "version", "skills"}:
        if (raw["version"] is not None and (type(raw["version"]) is not int or raw["version"] < 1)
                or not isinstance(raw["skills"], list) or len(raw["skills"]) > 100):
            raise ValueError("Invalid frozen declarative policy")
        skills = [Skill.parse(s) for s in raw["skills"]]
        for skill in skills:
            caps.authorize(skill.action)
        return dict(skills=skills, version=raw["version"])
    if kind in ("plan", "hierarchy") and set(raw) == {"kind", "plan"}:
        plan = (Hierarchy if kind == "hierarchy" else Plan).parse(raw["plan"])
        plan.validate_scope(caps)
        return dict(plan=plan)
    if kind == "tool" and set(raw) == {"kind", "tool"}:
        desc = raw["tool"]
        if not isinstance(desc, dict) or not isinstance(desc.get("id"), str):
            raise ValueError("Invalid frozen tool policy")
        tool = _tool(registry, runtime, caps, desc["id"])
        if tool.describe() != desc:
            raise ValueError("Selected tool approval or runtime changed; reselect or reset")
        return dict(tool=tool)
    raise ValueError("Invalid frozen policy fields")


class PolicyStore:
    """Immutable selections and audit reports, separate from declarative versions."""
    def __init__(self, profile):
        self.profile = profile
        with closing(profile.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS policy_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL NOT NULL,
                    environment TEXT NOT NULL, scope TEXT NOT NULL, seeds TEXT NOT NULL,
                    policy TEXT NOT NULL, run TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS policy_runs (
                    id TEXT PRIMARY KEY, created REAL NOT NULL, report TEXT NOT NULL);
            """)

    def current(self):
        with closing(self.profile.connect()) as db:
            row = db.execute("""SELECT id,environment,scope,seeds,policy,run
                FROM policy_versions ORDER BY id DESC LIMIT 1""").fetchone()
        if row is None:
            return None
        return dict(id=row[0], environment=row[1], capabilities=json.loads(row[2]),
                    seeds=json.loads(row[3]), policy=json.loads(row[4]), run=row[5])

    def list(self):
        with closing(self.profile.connect()) as db:
            versions = [dict(id=i, policy=json.loads(p), run=r)
                        for i, p, r in db.execute("SELECT id,policy,run FROM policy_versions ORDER BY id DESC LIMIT 100")]
            runs = [json.loads(row[0]) for row in db.execute("SELECT report FROM policy_runs ORDER BY created DESC LIMIT 100")]
        return dict(current=self.current(), versions=versions, runs=runs)

    def _scope(self, environment, factory, current):
        caps = capabilities_for(factory)
        self.profile.check_environment(environment)
        seeds = self.profile.evaluation_seeds(EVALUATION_SEEDS)
        if current and (current["environment"] != environment or current["capabilities"] != caps.describe()
                        or current["seeds"] != list(seeds)):
            raise ValueError("Selected policy benchmark scope changed")
        return caps, seeds

    def _commit(self, current, decl_version, environment, caps, seeds, report, winner):
        ident = uuid.uuid4().hex
        with closing(self.profile.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            actual = db.execute("SELECT MAX(id) FROM policy_versions").fetchone()[0]
            actual_decl = db.execute("SELECT MAX(id) FROM versions").fetchone()[0]
            if actual != (current["id"] if current else None) or actual_decl != decl_version:
                raise RuntimeError("Champion changed during policy evaluation")
            promoted = None
            if winner is not None:
                cursor = db.execute("""INSERT INTO policy_versions(created,environment,scope,seeds,policy,run)
                    VALUES (?,?,?,?,?,?)""", (time.time(), environment, canonical(caps.describe()),
                    canonical(seeds), canonical(winner), ident))
                promoted = cursor.lastrowid
            report = dict(report, id=ident, promoted=promoted)
            db.execute("INSERT INTO policy_runs VALUES (?,?,?)", (ident, time.time(), canonical(report)))
        return report

    def select(self, environment, factory, goal, *, runtime=None, tool_ids=(), plans=(), max_steps=MAX_EXECUTED_STEPS):
        if type(max_steps) is not int or not 1 <= max_steps <= MAX_EXECUTED_STEPS:
            raise ValueError("Invalid policy evaluation step limit")
        if len(tool_ids) + len(plans) > MAX_CANDIDATES-1 or len(set(tool_ids)) != len(tool_ids):
            raise ValueError("Too many or duplicate policy candidates")
        current = self.current()
        caps, seeds = self._scope(environment, factory, current)
        registry = ToolRegistry(self.profile)
        decl = declarative(self.profile)
        baseline = current["policy"] if current else decl
        candidates = [decl] if decl != baseline else []
        candidates.extend(dict(kind="hierarchy" if isinstance(p, Hierarchy) else "plan",
                               plan=(Hierarchy if isinstance(p, Hierarchy) else Plan).parse(p.to_dict()).to_dict())
                          for p in plans)
        if runtime is not None and not tool_ids:
            contract = ACTION_CONTRACT if caps.extended else KEY_CONTRACT
            with closing(registry.connect()) as db:
                tool_ids = tuple(row[0] for row in db.execute("""SELECT t.id FROM tools t JOIN approvals a
                    ON a.tool=t.id JOIN validations v ON v.id=a.validation AND v.tool=t.id
                    WHERE t.contract=? AND v.image=? AND v.passed=1
                    ORDER BY t.created,t.id LIMIT ?""",
                    (contract, runtime.image, MAX_CANDIDATES-len(candidates))))
            explicit = False
        else:
            explicit = True
        skipped = []
        for ident in tool_ids:
            try:
                tool = _tool(registry, runtime, caps, ident)
            except ValueError:
                if explicit:
                    raise
                skipped.append(ident)
                continue
            candidates.append(dict(kind="tool", tool=tool.describe()))
        unique = {}
        for candidate in candidates:
            if candidate != baseline:
                unique[canonical(candidate)] = candidate
        candidates = list(unique.values())
        if len(candidates) > MAX_CANDIDATES:
            raise ValueError("Too many policy candidates")
        materialized = [materialize(raw, registry, runtime, caps) for raw in [baseline]+candidates]
        self.profile.bind_environment(environment)

        # Pair every candidate with the same baseline on each seed. Rotate
        # execution order to reduce systematic first/last-arm advantages.
        arms = [[] for _ in materialized]
        for offset, seed in enumerate(seeds):
            order = list(range(len(materialized)))
            shift = offset % len(order)
            for index in order[shift:] + order[:shift]:
                env = factory()
                try:
                    env.reset(seed)
                except BaseException:
                    env.close()
                    raise
                result = run_episode(env, self.profile, None, goal, max_steps=max_steps, max_age=120,
                                     mode="policy-evaluate", expected_capabilities=caps, **materialized[index])
                if result.unknown_rewards:
                    raise ValueError("Policy evaluation requires known native rewards")
                arms[index].append(result)

        base = arms[0]
        base_score = sum(r.reward or 0 for r in base)/len(base)
        reports = []
        winning = None
        best_rank = None
        for candidate, results in zip(candidates, arms[1:]):
            if any(old.initial_frame != new.initial_frame for old, new in zip(base, results)):
                raise ValueError("Policy evaluation initial frames differ")
            score = sum(r.reward or 0 for r in results)/len(results)
            complete = all(r.terminal and (candidate["kind"] not in ("plan", "hierarchy") or r.plan_completed) for r in results)
            no_regression = all((new.reward or 0) >= (old.reward or 0) for old, new in zip(base, results))
            gate = score > base_score and complete and no_regression
            steps = sum(r.steps for r in results)
            reports.append(dict(policy=candidate, score=score, terminal=complete, no_regression=no_regression,
                                gate=gate, steps=steps, sessions=[r.session for r in results],
                                per_seed=[r.reward or 0 for r in results]))
            rank = (score, -steps)
            if gate and (best_rank is None or rank > best_rank):
                winning, best_rank = candidate, rank
        for arguments in materialized:
            if "tool" in arguments:
                arguments["tool"].check_approval()
        report = dict(reason="benchmark", environment=environment, seeds=list(seeds), max_steps=max_steps,
                      scope=caps.describe(), baseline_version=current["id"] if current else None,
                      baseline=baseline, baseline_score=base_score, baseline_sessions=[r.session for r in base],
                      baseline_per_seed=[r.reward or 0 for r in base], candidates=reports, skipped=skipped,
                      selected=winning if winning is not None else baseline)
        return self._commit(current, decl["version"], environment, caps, seeds, report, winning)

    def reset(self, environment, factory):
        current = self.current()
        caps, seeds = self._scope(environment, factory, current)
        decl = declarative(self.profile)
        materialize(decl, ToolRegistry(self.profile), None, caps)
        self.profile.bind_environment(environment)
        return self._commit(current, decl["version"], environment, caps, seeds,
                            dict(reason="manual_reset", selected=decl), decl)

    def play(self, environment, factory, goal, *, runtime=None, seed=0, max_steps=MAX_EXECUTED_STEPS):
        if type(max_steps) is not int or not 1 <= max_steps <= MAX_EXECUTED_STEPS:
            raise ValueError("Invalid policy playback step limit")
        current = self.current()
        caps, _ = self._scope(environment, factory, current)
        raw = current["policy"] if current else declarative(self.profile)
        arguments = materialize(raw, ToolRegistry(self.profile), runtime, caps)
        self.profile.bind_environment(environment)
        env = factory()
        try:
            env.reset(seed)
        except BaseException:
            env.close()
            raise
        return run_episode(env, self.profile, None, goal, max_steps=max_steps, max_age=120,
                           mode="policy-play", expected_capabilities=caps, **arguments)
