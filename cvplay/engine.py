"""Bounded observation/action loop and benchmark-gated promotion."""
from __future__ import annotations

from dataclasses import dataclass
import time
import re

from .actions import action_dict, capabilities_for, action_authorized
from .action_tools import ApprovedActionTool
from .core import Action, Decision, Environment, Model, Skill, matching_skills, compact_skills
from .storage import Profile, Recording
from .relative import RelativeSkill, regions
from .exploration_memory import PersistentExplorer
from .analysis import analyze_session
from .objectives import VisualObjective
from .plans import Plan, PlanRunner
from .hierarchy import Hierarchy, HierarchyRunner


def _http_requests(model):
    # The Model protocol does not require gateway counters. In particular,
    # hasattr() is not sufficient for dynamic proxies or unittest.mock.Mock.
    value = getattr(model, "calls", None)
    decisions = getattr(model, "decisions", None)
    return value if type(value) is int and value >= 0 and type(decisions) is int else 0


# Fixed default paired reference seeds; not exhaustive for randomized games.
EVALUATION_SEEDS = (10001, 10002, 10003, 10004)


@dataclass(frozen=True)
class Result:
    session: str
    steps: int
    reward: float | None
    terminal: bool
    model_calls: int
    unknown_rewards: int = 0
    tool_calls: int = 0
    http_requests: int = 0
    initial_frame: str | None = None
    plan_completed: bool | None = None
    plan_steps: int = 0
    plan_stop: str | None = None
    recoveries: int = 0


def run_episode(env: Environment, profile: Profile, model: Model | None, goal: str, *,
                skills: list[Skill] | None = None, learn: bool = False, max_steps: int = 30,
                max_age: float = 30, settle: float = 0, mode: str = "play", version: int | None = None,
                objective: VisualObjective | None = None, tool=None, refresh_unchanged=False, expected_capabilities=None,
                plan: Plan | Hierarchy | None = None, temporal_samples: int = 0,
                recovery_budget: int | None = None, demonstration=None) -> Result:
    rec = None
    try:
        if type(max_steps) is not int or not 1 <= max_steps <= 1000 or not 0 < max_age <= 120 or not 0 <= settle <= 10:
            raise ValueError("Invalid execution limits")
        if type(temporal_samples) is not int or not 0 <= temporal_samples <= 4:
            raise ValueError("Invalid temporal sample count")
        if temporal_samples:
            from .temporal import MAX_STEPS
            if (mode not in ("play", "train") or plan is not None or tool is not None or
                    objective is not None or max_steps > MAX_STEPS):
                raise ValueError("Temporal sampling requires bounded direct gameplay without a visual objective proxy")
        if refresh_unchanged and (mode not in ("train", "evaluate") or tool is not None):
            raise ValueError("Freshness renewal is limited to resettable training/evaluation")
        if demonstration is not None or mode in ("demonstration-train","demonstration-development"):
            if (not isinstance(demonstration,dict) or set(demonstration)!={"game","seed","source","source_id","split"} or
                    demonstration["game"] not in ("neural-chain","actor-challenge") or
                    demonstration["split"] not in ("train","development") or mode!="demonstration-"+demonstration["split"] or
                    type(demonstration["seed"]) is not int or not 0<=demonstration["seed"]<=10**9 or
                    demonstration["source"] not in ("operator-sequence","frozen-agent") or
                    not isinstance(demonstration["source_id"],str) or not re.fullmatch(r"[a-f0-9]{64}",demonstration["source_id"]) or
                    learn is not True or objective is not None or tool is not None or plan is not None or skills or temporal_samples):
                raise ValueError("Invalid demonstration recording context")
        operator_context = None
        if mode == "operator-visual-demo":
            from .operator_demonstrations import OperatorPolicy, context, game_scope
            if (type(model) is not OperatorPolicy or learn or objective is not None or tool is not None
                    or plan is not None or skills or temporal_samples or demonstration is not None):
                raise ValueError("Operator recording requires exclusive offline operator input")
            operator_context = model.context
            expected = context(operator_context["game"],operator_context["split"],operator_context["seed"])
            factory, approved = game_scope(expected["game"])
            if operator_context != expected or type(env) is not factory or model.caps != approved:
                raise ValueError("Operator demonstration environment differs")
        request_start = _http_requests(model)
        from .models import OpenAIModel
        telemetry_model = model if issubclass(type(model),OpenAIModel) else None
        telemetry_start = telemetry_model.telemetry() if telemetry_model is not None else {}
        caps = capabilities_for(env)
        if isinstance(model, PersistentExplorer):
            model.check_profile(profile, caps)
        if expected_capabilities is not None and caps != expected_capabilities:
            raise ValueError("Benchmark environment action scope differs from approved scope")
        if isinstance(tool, ApprovedActionTool):
            if caps != tool.capabilities:
                raise ValueError("Environment action scope differs from approved scope")
            tool.check_approval()
        skills = list(skills or [])
        runner = None
        if recovery_budget is not None:
            from .recovery import RecoveryRunner, MAX_RECOVERIES
            if (not isinstance(plan, Hierarchy) or mode != "recovery-play" or objective is not None or
                    type(recovery_budget) is not int or not 0 <= recovery_budget <= MAX_RECOVERIES):
                raise ValueError("Recovery requires an explicit bounded reference hierarchy")
        if plan is not None:
            if not isinstance(plan, (Plan, Hierarchy)) or model is not None or tool is not None or skills or learn:
                raise ValueError("Plan execution must use an exclusive frozen plan")
            runner = (RecoveryRunner(plan, caps, max_recoveries=recovery_budget) if recovery_budget is not None else
                      HierarchyRunner(plan, caps) if isinstance(plan, Hierarchy) else PlanRunner(plan, caps))
        eligible = [s for s in skills if action_authorized(caps, s.action)]
        calls = 0
        replay_scope = None
        if mode == "train" and learn and objective is None and not temporal_samples:
            from .replay import _scope
            try:
                replay_scope = _scope(profile, caps)
            except ValueError:
                pass  # Unbound, live and external profiles are not replay-v1 inputs.
        rec = Recording(profile.root)
        rec.event("configuration", mode=mode, learn=learn, replay_scope=replay_scope, version=version, skills=[s.to_dict() for s in skills],
                  max_steps=max_steps, max_age=max_age, refresh_unchanged=refresh_unchanged,
                  temporal_samples=temporal_samples, recovery_budget=recovery_budget,
                  objective=objective.describe() if objective else None,
                  tool=tool.describe() if tool else None, action_capabilities=caps.describe(),
                  **({"demonstration":dict(demonstration)} if demonstration is not None else {}),
                  **({"operator_demonstration":operator_context} if operator_context is not None else {}),
                  **({"plan": runner.plan.to_dict()} if runner is not None else {}))
        total, known, terminal, calls, steps, unknown = 0.0, False, False, 0, 0, 0
        tool_calls = 0
        history = profile.history() if learn else []
        obs = env.observe()
        initial_frame = obs.digest
        terminal = objective.initial_terminal(obs) if objective else False
        rec.event("initial_observation", frame=rec.frame(obs), terminal=terminal,
                  terminal_source="visual_proxy" if objective else "unknown", geometry=obs.geometry)
        for step in range(0 if terminal else max_steps):
            before = rec.frame(obs)
            fixed = [s for s in eligible if not isinstance(s, RelativeSkill)]
            relative = [s for s in eligible if isinstance(s, RelativeSkill)]
            actions = {s.action for s in matching_skills(obs, fixed)}
            if relative:
                visible = regions(obs)
                actions.update(a for s in relative
                               if (a := s.resolve(obs, visible=visible)) is not None
                               and action_authorized(caps, a))
            if runner is not None:
                decision = Decision(runner.propose(obs, caps))
                source = "plan"
            elif len(actions) == 1:
                decision = Decision(next(iter(actions)))
                source = "skill"
            elif tool is not None:
                tool_calls += 1
                if isinstance(tool, ApprovedActionTool):
                    proposal = tool.propose_action(obs, caps)
                else:
                    proposal = tool.propose(obs, env.allowed_keys)
                    if proposal is not None and not isinstance(proposal, Action):
                        raise ValueError("Python tools use the legacy key-only contract")
                decision = Decision(proposal)
                source = "tool"
            elif model is not None:
                calls += 1
                extended = getattr(model, "decide_action", None) if caps.extended else None
                decision = (extended(obs, caps, history[-20:], goal) if extended else
                            model.decide(obs, env.allowed_keys, history[-20:], goal))
                source = "operator" if operator_context is not None else "model"
            else:
                rec.event("stop", reason="no unambiguous skill")
                break
            if decision.action is None:
                rec.event("stop", reason=runner.reason or "plan complete" if runner is not None else "agent stopped")
                break
            caps.authorize(decision.action)
            if not refresh_unchanged and time.monotonic() - obs.captured_at > max_age:
                raise RuntimeError("Stale observation; refusing action")
            # Re-observe before executing: window changes during a model call must not
            # cause an action based on a different screen. Live animations may require
            # a future validated state comparator instead of this conservative check.
            fresh = env.observe()
            if fresh.digest != obs.digest or fresh.geometry != obs.geometry:
                rec.event("stop", reason="screen changed before action")
                break
            if refresh_unchanged:
                obs = fresh
            if time.monotonic() - obs.captured_at > max_age:
                raise RuntimeError("Stale observation; refusing action")
            skill = None
            if isinstance(decision.skill, RelativeSkill):
                if decision.skill.resolve(obs) == decision.action:
                    skill = decision.skill
            elif isinstance(decision.skill, Skill) and decision.skill.action == decision.action and decision.skill.matches(obs):
                skill = decision.skill
            rec.event("action_request", step=step, before=before, key=decision.action.key, source=source,
                      hypothesis=decision.hypothesis, candidate=skill.to_dict() if skill else None,
                      action=action_dict(decision.action), geometry=obs.geometry,
                      **(runner.context() if isinstance(runner, HierarchyRunner) else {}))
            if capabilities_for(env) != caps:
                raise RuntimeError("Environment capabilities changed; start a new session")
            if source == "tool":
                tool.check_approval()
            if time.monotonic() - obs.captured_at > max_age:
                raise RuntimeError("Stale observation; refusing action")
            outcome = env.act(decision.action)
            if settle:
                time.sleep(settle)
            after = env.observe()
            reward_source = "native"
            if objective and outcome.reward is None and not outcome.terminal:
                outcome = objective.assess(obs, after, outcome)
                reward_source = "visual_proxy"
            after_file = rec.frame(after)
            steps += 1
            terminal = outcome.terminal
            if outcome.reward is not None:
                known = True
                total += outcome.reward
            else:
                unknown += 1
            evidence = {"before": obs.digest, "after": after.digest, "key": decision.action.key,
                        "action": action_dict(decision.action),
                        "hypothesis": decision.hypothesis, "reward": outcome.reward, "reward_source": reward_source}
            history.append(evidence)
            rec.event("action_result", step=step, after=after_file, reward=outcome.reward, terminal=terminal, reward_source=reward_source, geometry=after.geometry)
            if learn:
                memory = (model.memory_update(obs, decision.action, outcome, reward_source)
                          if source == "model" and isinstance(model, PersistentExplorer) else None)
                profile.record(rec.id, step, obs.digest, after.digest, decision.action.key,
                               decision.hypothesis, outcome.reward, skill, reward_source=reward_source,
                               **({"exploration": memory} if memory is not None else {}))
            # Optional feedback hook: only the outcome of this model decision,
            # after it was recorded, never a guess based on historical frame hashes.
            if learn and source == "model":
                hook = "observe_outcome" if isinstance(decision.action, Action) else "observe_action_outcome"
                feedback = getattr(model, hook, None)
                if feedback is not None:
                    feedback(obs, decision.action, outcome, reward_source)
            if runner is not None:
                runner.advance(obs, decision.action, after, outcome, reward_source)
                rec.event("plan_progress", completed_steps=runner.index, complete=runner.complete, reason=runner.reason,
                          **({"completed_subgoals": runner.subgoal_index} if isinstance(runner, HierarchyRunner) else {}),
                          **(runner.progress() if recovery_budget is not None else {}))
            obs = after
            if not terminal:
                for _ in range(temporal_samples):
                    time.sleep(.05)
                    obs = env.observe()
                    rec.event("temporal_sample", step=step, frame=rec.frame(obs), geometry=obs.geometry)
            if terminal or (runner is not None and (runner.complete or runner.reason)):
                break
        requests = max(0, _http_requests(model) - request_start)
        result = Result(rec.id, steps, total if known else None, terminal, calls, unknown, tool_calls, requests, initial_frame,
                        runner.complete if runner is not None else None, runner.index if runner is not None else 0,
                        (runner.reason or (None if runner.complete else "episode ended before plan completed"))
                        if runner is not None else None,
                        runner.recoveries if recovery_budget is not None else 0)
        if telemetry_model is not None:
            telemetry = telemetry_model.telemetry()
            rec.event("model_telemetry", **{k:v-telemetry_start[k] for k,v in telemetry.items() if type(v) is int},
                      last_completion=telemetry["last_completion"] if requests else None)
        rec.event("session_end", steps=steps, reward=result.reward, terminal=terminal, model_calls=calls, unknown_rewards=unknown, tool_calls=tool_calls, http_requests=requests,
                  **({"plan_completed": result.plan_completed, "plan_steps": result.plan_steps, "plan_stop": result.plan_stop}
                     if runner is not None else {}),
                  **(runner.progress() if recovery_budget is not None else {}))
        return result
    except BaseException as exc:
        try:
            if rec is not None:
                if telemetry_model is not None:
                    telemetry = telemetry_model.telemetry()
                    rec.event("model_telemetry", **{k:v-telemetry_start[k] for k,v in telemetry.items() if type(v) is int},
                              last_completion=telemetry["last_completion"] if _http_requests(model)>request_start else None)
                rec.event("session_error", error_type=type(exc).__name__,
                          http_requests=max(0, _http_requests(model)-request_start), model_calls=calls)
        except Exception:
            pass
        raise
    finally:
        env.close()


def train_iteration(factory, profile: Profile, model: Model, goal: str, *, episodes=3, max_steps=20, seed=None,
                    max_age=30, evaluation_seeds=None, allow_efficient_ties=False,
                    before_evaluation=None) -> dict:
    if type(episodes) is not int or not 1 <= episodes <= 100:
        raise ValueError("Invalid episode count")
    if type(max_steps) is not int or not 1 <= max_steps <= 1000 or not 0 < max_age <= 120:
        raise ValueError("Invalid execution limits")
    if seed is not None and (type(seed) is not int or not 0 <= seed <= 10**9-episodes):
        raise ValueError("Invalid training seed")
    evaluation_seeds = profile.evaluation_seeds(EVALUATION_SEEDS, evaluation_seeds)
    seed = profile.reserve_training_seeds(episodes, evaluation_seeds, explicit=seed)
    version, champion = profile.champion()
    def create(seed):
        env = factory()
        try:
            env.reset(seed)
        except BaseException:
            env.close()
            raise
        return env

    training = []
    for i in range(episodes):
        env = create(seed + i)
        training.append(run_episode(env, profile, model, goal, learn=True, max_steps=max_steps, mode="train",
                                    max_age=max_age, refresh_unchanged=True))
    candidate = profile.candidates()
    if allow_efficient_ties:
        candidate = compact_skills(candidate)
    # Freeze the candidate before diagnostics; diagnostic evidence cannot
    # expand this iteration's evaluated policy.
    experiments = before_evaluation() if before_evaluation is not None else None
    # Fixed disjoint evaluation seeds; policies frozen, no LLM and no knowledge writes.
    def evaluate(skills):
        results = []
        for value in evaluation_seeds:
            env = create(value)
            results.append(run_episode(env, profile, None, goal, skills=skills, max_steps=max_steps, mode="evaluate", version=version,
                                       max_age=max_age, refresh_unchanged=True))
        if any(r.unknown_rewards for r in results):
            raise ValueError("Evaluation requires observable objective rewards")
        return sum(r.reward or 0 for r in results) / len(results), results
    baseline, old = evaluate(champion)
    score, new = evaluate(candidate)
    promoted = None
    efficient = (sum(r.steps for r in old), sum(r.steps for r in new), len(champion), len(candidate))
    # A resettable benchmark must present the same initial state to both arms.
    # This is visual evidence of pairing, not proof of hidden-state identity.
    if any(o.initial_frame != n.initial_frame for o,n in zip(old,new)):
        raise ValueError("Paired evaluation initial frames differ")
    train_frames = {r.initial_frame for r in training}
    evaluation_frames = {r.initial_frame for r in new}
    coverage = dict(training_initial_frames=len(train_frames), evaluation_initial_frames=len(evaluation_frames),
                    shared_initial_frames=len(train_frames & evaluation_frames),
                    evaluation_episodes=len(evaluation_seeds))
    no_regression = all((n.reward or 0) >= (o.reward or 0) for o,n in zip(old,new))
    tie = (allow_efficient_ties and version is not None and score == baseline and
           all(o.terminal for o in old) and all(n.steps <= o.steps for o,n in zip(old,new)) and
           efficient[3] <= efficient[2] and
           (efficient[1] < efficient[0] or efficient[3] < efficient[2]))
    if (score > baseline or tie) and no_regression and candidate and all(r.terminal for r in new):
        promoted = profile.promote(candidate, score, baseline, expected_version=version,
                                   efficiency=efficient if tie else None,
                                   benchmark=dict(seeds=evaluation_seeds, coverage=coverage,
                                                  baseline_sessions=[r.session for r in old],
                                                  candidate_sessions=[r.session for r in new]))
    return {"coverage": coverage, "promotion_gate": dict(all_terminal=all(r.terminal for r in new), no_regression=no_regression,
                                   efficiency_improvement=tie, baseline_steps=efficient[0], candidate_steps=efficient[1],
                                   baseline_skills=efficient[2]),
            "training_seeds": list(range(seed,seed+episodes)), "evaluation_seeds": list(evaluation_seeds),
            "http_requests": sum(r.http_requests for r in training), "training_sessions": [r.session for r in training], "baseline": baseline,
            "candidate_score": score, "candidate_skills": len(candidate), "promoted": promoted,
            "baseline_sessions": [r.session for r in old], "candidate_sessions": [r.session for r in new],
            "improvements": [analyze_session(profile.root, r.session) for r in training],
            **({"experiments": experiments} if before_evaluation is not None else {})}
