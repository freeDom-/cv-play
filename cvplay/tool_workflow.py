"""Bounded refinement and reference benchmarks; never grant tool approval."""
from contextlib import closing
from dataclasses import asdict
import json
import re
import time
import uuid

from .engine import EVALUATION_SEEDS, run_episode
from .sandbox import IMAGE_ID, RUNTIME_POLICY, checked_source
from .storage import canonical
from .tools import ApprovedTool, evaluate_fixtures, fixture_descriptions
from .action_tools import (KEY_CONTRACT, ACTION_CONTRACT, ACTION_POLICY, ApprovedActionTool,
                           scope_dict, describe_fixtures, evaluate_action_fixtures)


class WorkflowStore:
    """Durable audit events. A crash leaves a partial, inspectable run, not a resumable job."""
    def __init__(self, registry):
        self.registry = registry
        with closing(registry.connect()) as db, db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS tool_workflows (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL, state TEXT NOT NULL,
                    parameters TEXT NOT NULL, created REAL NOT NULL, summary TEXT);
                CREATE TABLE IF NOT EXISTS tool_workflow_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    workflow TEXT NOT NULL REFERENCES tool_workflows(id), event TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS tool_workflow_event_index ON tool_workflow_events(workflow,seq);
            ''')

    def start(self, kind, parameters):
        ident = uuid.uuid4().hex
        with closing(self.registry.connect()) as db, db:
            db.execute("INSERT INTO tool_workflows VALUES (?,?, 'running',?,?,NULL)",
                       (ident, kind, canonical(parameters), time.time()))
        return ident

    def event(self, ident, event):
        with closing(self.registry.connect()) as db, db:
            if db.execute("""INSERT INTO tool_workflow_events(workflow,event)
                    SELECT id,? FROM tool_workflows WHERE id=? AND state='running'""",
                          (canonical(event), ident)).rowcount != 1:
                raise ValueError("Workflow is not running")

    def finish(self, ident, state, summary):
        if state not in ("complete", "failed", "interrupted"):
            raise ValueError("Invalid final workflow state")
        with closing(self.registry.connect()) as db, db:
            if db.execute("UPDATE tool_workflows SET state=?,summary=? WHERE id=? AND state='running'",
                          (state, canonical(summary), ident)).rowcount != 1:
                raise ValueError("Workflow is not running")
        return self.get(ident)

    def get(self, ident):
        with closing(self.registry.connect()) as db:
            db.execute("BEGIN")
            row = db.execute("SELECT kind,state,parameters,summary FROM tool_workflows WHERE id=?", (ident,)).fetchone()
            if row is None:
                raise ValueError("Unknown tool workflow")
            events = db.execute("SELECT event FROM tool_workflow_events WHERE workflow=? ORDER BY seq", (ident,)).fetchall()
        return dict(id=ident, kind=row[0], state=row[1], parameters=json.loads(row[2]),
                    summary=json.loads(row[3]) if row[3] else None, events=[json.loads(r[0]) for r in events])

    def list(self):
        with closing(self.registry.connect()) as db:
            rows = db.execute("SELECT id,kind,state FROM tool_workflows ORDER BY rowid DESC LIMIT 100").fetchall()
        return [dict(id=i, kind=k, state=s) for i,k,s in rows]


def refine_tool(registry, sandbox, model, initial_id, name, development, holdout, goal, *, max_repairs=3, capabilities=None):
    """Repair behavioral mismatches and classified candidate errors using development cases only.

    Unclassified execution errors stop the run, since they may signal lost isolation. The
    holdout runs once on the final candidate and is never sent to the model.
    Only the final independent report is eligible for explicit approval.
    """
    if type(max_repairs) is not int or not 1 <= max_repairs <= 5:
        raise ValueError("Expected 1–5 repair requests")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", name):
        raise ValueError("Invalid tool name")
    if not IMAGE_ID.fullmatch(sandbox.image):
        raise ValueError("Invalid runtime image")
    if not isinstance(goal, str) or not 1 <= len(goal.strip()) <= 1000:
        raise ValueError("Invalid repair goal")
    contract = registry.contract(initial_id)
    extended = contract == ACTION_CONTRACT
    if extended != (capabilities is not None):
        raise ValueError("Refinement requires an explicit action-v2 scope; key-v1 does not accept a scope")
    development, holdout = tuple(development), tuple(holdout)
    scope = scope_dict(capabilities) if extended else None
    if extended:
        dev, held = (describe_fixtures(cases, capabilities) for cases in (development, holdout))
    else:
        dev, held = fixture_descriptions(development), fixture_descriptions(holdout)
    if {d["pixels"] for d in dev} & {d["pixels"] for d in held}:
        raise ValueError("Development and holdout decoded frames overlap")
    source = registry.get(initial_id)
    ident = initial_id
    seen = {source}
    store = WorkflowStore(registry)
    run = store.start("refinement", dict(initial_tool=initial_id, name=name, image=sandbox.image,
                      runtime_policy=ACTION_POLICY if extended else RUNTIME_POLICY, contract=contract, scope=scope,
                      max_repairs=max_repairs, development=dev, holdout=held, goal=goal))
    try:
        for attempt in range(max_repairs + 1):
            store.event(run, dict(stage="development_started", attempt=attempt, tool=ident))
            results = (evaluate_action_fixtures(source, development, sandbox, capabilities) if extended
                       else evaluate_fixtures(source, development, sandbox))
            store.event(run, dict(stage="development", attempt=attempt, tool=ident, results=results))
            if any("error" in r for r in results):
                return store.finish(run, "failed", dict(reason="execution_error", candidate=ident, repairs=attempt))
            if len(results) == len(development) and all(r["passed"] for r in results):
                store.event(run, dict(stage="holdout_started", tool=ident))
                report = registry.validate(ident, holdout, sandbox, require_unapproved=True, capabilities=capabilities)
                store.event(run, dict(stage="holdout", tool=ident, validation=report["id"], passed=report["passed"]))
                return store.finish(run, "complete" if report["passed"] else "failed",
                                    dict(reason="holdout_passed" if report["passed"] else "holdout_failed",
                                         candidate=ident, validation=report["id"], repairs=attempt))
            if attempt == max_repairs:
                return store.finish(run, "failed", dict(reason="repair_budget", candidate=ident, repairs=attempt))
            failed = next(i for i,r in enumerate(results) if not r["passed"])
            # Only development labels and one development screenshot are sent.
            from .engine import _http_requests
            request_start = _http_requests(model)
            try:
                if extended:
                    feedback = dict(example=failed, cases=[dict(expected=d["expected"], **r)
                                                            for d,r in zip(dev,results)])
                    replacement = checked_source(model.repair_action_tool(development[failed].frame, capabilities,
                                                                          source, feedback, goal))
                else:
                    feedback = dict(example=failed, cases=[dict(expected=d["expected"], keys=d["keys"], **r)
                                                            for d,r in zip(dev,results)])
                    replacement = checked_source(model.repair_tool(development[failed].frame, development[failed].keys,
                                                                   source, feedback, goal))
            finally:
                store.event(run, dict(stage="model_request", attempt=attempt+1,
                                      http_requests=max(0, _http_requests(model)-request_start)))
            if replacement in seen:
                return store.finish(run, "failed", dict(reason="repeated_source", candidate=ident, repairs=attempt+1))
            seen.add(replacement)
            parent = ident
            ident = registry.stage(name, replacement, contract=contract)
            source = replacement
            store.event(run, dict(stage="repair", parent=parent, tool=ident, attempt=attempt+1))
    except BaseException as exc:
        store.finish(run, "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                     dict(reason=type(exc).__name__, candidate=ident))
        raise


def benchmark_tool(registry, sandbox, ident, environment, factory, goal, *, max_steps=10, capabilities=None):
    """Compare a pinned approved tool with the frozen declarative champion."""
    if type(max_steps) is not int or not 1 <= max_steps <= 30:
        raise ValueError("Invalid benchmark step limit")
    profile = registry.profile
    profile.check_environment(environment)
    tool = (ApprovedActionTool(registry, ident, sandbox, capabilities) if capabilities is not None
            else ApprovedTool(registry, ident, sandbox))
    version, champion = profile.champion()
    profile.bind_environment(environment)
    evaluation_seeds = profile.evaluation_seeds(EVALUATION_SEEDS)
    store = WorkflowStore(registry)
    run = store.start("benchmark", dict(environment=environment, tool=tool.describe(), champion=version,
                      seeds=evaluation_seeds, max_steps=max_steps, goal=goal, arm_order="alternating"))
    try:
        arms = {"baseline": [], "candidate": []}
        for index, seed in enumerate(evaluation_seeds):
            order = tuple(arms) if index % 2 == 0 else tuple(reversed(arms))
            for arm in order:
                tool.check_approval()
                env = factory()
                try:
                    env.reset(seed)
                except BaseException:
                    env.close()
                    raise
                result = run_episode(env, profile, None, goal, mode="tool-benchmark-"+arm,
                                     skills=champion if arm == "baseline" else [], version=version if arm == "baseline" else None,
                                     tool=tool if arm == "candidate" else None, max_steps=max_steps, max_age=120,
                                     expected_capabilities=capabilities)
                store.event(run, dict(arm=arm, seed=seed, **asdict(result)))
                if result.unknown_rewards:
                    raise ValueError("Benchmark requires complete native rewards")
                arms[arm].append(result)
        tool.check_approval()
        if any(o.initial_frame != n.initial_frame for o,n in zip(arms["baseline"], arms["candidate"])):
            raise ValueError("Paired evaluation initial frames differ")
        summary = {arm: dict(score=sum(r.reward or 0 for r in results)/len(results),
                             terminal=sum(r.terminal for r in results), episodes=len(results),
                             steps=sum(r.steps for r in results), tool_calls=sum(r.tool_calls for r in results))
                   for arm,results in arms.items()}
        summary["improves_baseline"] = summary["candidate"]["score"] > summary["baseline"]["score"]
        summary["all_terminal"] = all(r.terminal for r in arms["candidate"])
        summary["pairs"] = [dict(seed=seed, score_delta=(new.reward or 0) - (old.reward or 0),
                                 baseline_terminal=old.terminal, candidate_terminal=new.terminal)
                            for seed, old, new in zip(evaluation_seeds, arms["baseline"], arms["candidate"])]
        summary["meets_reference_gate"] = (summary["improves_baseline"] and summary["all_terminal"]
                                           and all(pair["score_delta"] >= 0 for pair in summary["pairs"]))
        return store.finish(run, "complete", summary)
    except BaseException as exc:
        store.finish(run, "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", dict(reason=type(exc).__name__))
        raise
