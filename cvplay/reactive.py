"""Bounded local reactive gameplay with exact fresh-frame dispatch checks.

Capture, decision and dispatch stay on the environment owner thread. A changed
screen discards the proposal; no approximate scene match authorizes input.
"""
from pathlib import Path
import json
import math
import time

from .actions import capabilities_for, action_authorized, action_dict
from .core import Skill, matching_skills
from .relative import RelativeSkill, regions
from .storage import Recording

MAX_SKILLS = 100
MAX_TICKS = 2000
MAX_ACTIONS = 256
MAX_SPEC_BYTES = 65536


def load_catalog(path):
    with Path(path).open("rb") as fp:
        data = fp.read(MAX_SPEC_BYTES+1)
    if len(data) > MAX_SPEC_BYTES:
        raise ValueError("Reactive catalog exceeds size limit")
    def unique(pairs):
        result = {}
        for key,value in pairs:
            if key in result:
                raise ValueError("Duplicate reactive catalog field")
            result[key] = value
        return result
    raw = json.loads(data.decode("utf-8"), object_pairs_hook=unique)
    if not isinstance(raw,dict) or set(raw) != {"schema_version","skills"} or type(raw["schema_version"]) is not int or raw["schema_version"] != 1:
        raise ValueError("Invalid reactive catalog")
    if not isinstance(raw["skills"],list) or not 1 <= len(raw["skills"]) <= MAX_SKILLS:
        raise ValueError("Invalid reactive skill count")
    return [Skill.parse(s) for s in raw["skills"]]


def limits(seconds, interval_ms, max_age_ms, max_actions, max_ticks):
    if (type(seconds) not in (int,float) or not .1 <= seconds <= 120 or
            type(interval_ms) is not int or not 20 <= interval_ms <= 1000 or
            type(max_age_ms) is not int or not 10 <= max_age_ms <= 1000 or
            type(max_actions) is not int or not 1 <= max_actions <= MAX_ACTIONS or
            type(max_ticks) is not int or not 1 <= max_ticks <= MAX_TICKS):
        raise ValueError("Invalid reactive scheduling limits")


def freeze(skills, caps):
    if not isinstance(skills,(list,tuple)) or not 1 <= len(skills) <= MAX_SKILLS:
        raise ValueError("Invalid reactive skill count")
    frozen = tuple(Skill.parse(s.to_dict()) for s in skills)
    for skill in frozen:
        caps.authorize(skill.action)
    return frozen


def propose(obs, skills, caps):
    fixed = [s for s in skills if not isinstance(s,RelativeSkill)]
    relative = [s for s in skills if isinstance(s,RelativeSkill)]
    matches = {s.action for s in matching_skills(obs,fixed)}
    if relative:
        visible = regions(obs)
        matches.update(a for s in relative if (a := s.resolve(obs,visible=visible)) is not None
                       and action_authorized(caps,a))
    return next(iter(matches)) if len(matches) == 1 else None


def _age(obs, now):
    age = now-obs.captured_at
    if not math.isfinite(age) or age < 0:
        raise ValueError("Invalid observation timestamp")
    return age


def run_reactive(env, profile, skills, *, seconds=10, interval_ms=50, max_age_ms=100,
                 max_actions=32, max_ticks=MAX_TICKS, cancelled=None, expected_capabilities=None,
                 _clock=time.monotonic, _sleep=time.sleep):
    """Synchronous scheduler, no model, learning, policy promotion or input queue.

    Every action is re-proposed from its own captured frame and verified against
    a second exact capture. If the screen changes, no stale action is dispatched.
    """
    rec = None
    try:
        limits(seconds,interval_ms,max_age_ms,max_actions,max_ticks)
        caps = capabilities_for(env)
        if expected_capabilities is not None and caps != expected_capabilities:
            raise ValueError("Reactive capability scope changed")
        skills = freeze(skills,caps)
        if cancelled is not None and not callable(cancelled):
            raise ValueError("Invalid cancellation hook")
        cancellation = cancelled or (lambda: False)
        latched = False
        def cancelled():
            nonlocal latched
            latched = latched or bool(cancellation())
            return latched
        start = _clock()
        deadline = start+seconds
        next_tick = start
        rec = Recording(profile.root)
        rec.event("configuration",mode="reactive",skills=[s.to_dict() for s in skills],
                  action_capabilities=caps.describe(),seconds=seconds,interval_ms=interval_ms,
                  max_age_ms=max_age_ms,max_actions=max_actions,max_ticks=max_ticks)
        ticks = actions = captures = changed = stale = unmatched = missed = unknown = 0
        terminal = False
        total = 0.0
        known = False
        last_digest = None
        last_capture = None
        latency = []
        decision_ms = []
        stop = "tick budget"
        while ticks < max_ticks:
            if cancelled():
                stop = "cancelled"
                break
            now = _clock()
            if now >= deadline:
                stop = "deadline"
                break
            if now < next_tick:
                _sleep(min(next_tick-now,deadline-now,.02))
                continue
            ticks += 1
            next_tick = now+interval_ms/1000
            obs = env.observe()
            captures += 1
            _age(obs,_clock())
            if last_capture is not None and obs.captured_at < last_capture:
                raise ValueError("Observation timestamps out of order")
            last_capture = obs.captured_at
            if captures == 1:
                rec.event("initial_observation",frame=rec.frame(obs),terminal=False,
                          terminal_source="unknown",geometry=obs.geometry)
            if obs.digest != last_digest:
                changed += 1
                last_digest = obs.digest
            before = _clock()
            if _age(obs,before) > max_age_ms/1000:
                stale += 1
                rec.event("reactive_skip",reason="stale capture",tick=ticks)
                continue
            action = propose(obs,skills,caps)
            decision_ms.append((_clock()-before)*1000)
            if action is None:
                unmatched += 1
                continue
            caps.authorize(action)
            if cancelled() or _clock() >= deadline:
                stop = "cancelled" if cancelled() else "deadline"
                break
            name = rec.frame(obs)
            if cancelled() or _clock() >= deadline:
                stop = "cancelled" if cancelled() else "deadline"
                break
            fresh = env.observe()
            captures += 1
            _age(fresh,_clock())
            if fresh.captured_at < last_capture:
                raise ValueError("Observation timestamps out of order")
            last_capture = fresh.captured_at
            if fresh.digest != obs.digest or fresh.geometry != obs.geometry:
                missed += 1
                rec.event("reactive_skip",reason="screen changed before action",tick=ticks)
                continue
            if _age(obs,_clock()) > max_age_ms/1000 or _age(fresh,_clock()) > max_age_ms/1000:
                stale += 1
                rec.event("reactive_skip",reason="stale proposal",tick=ticks)
                continue
            if capabilities_for(env) != caps:
                raise RuntimeError("Reactive capability scope changed")
            rec.event("action_request",step=actions,before=name,key=action.key,source="skill",
                      action=action_dict(action),geometry=obs.geometry,tick=ticks)
            if capabilities_for(env) != caps:
                raise RuntimeError("Reactive capability scope changed")
            caps.authorize(action)
            stopped = cancelled()
            now = _clock()
            age = _age(obs,now)
            if stopped or now >= deadline or age > max_age_ms/1000:
                stop = "cancelled" if stopped else "deadline" if now >= deadline else "stale before dispatch"
                rec.event("stop",reason=stop)
                break
            latency.append(age*1000)
            outcome = env.act(action)
            actions += 1
            terminal = outcome.terminal
            if outcome.reward is None:
                unknown += 1
            else:
                known = True
                total += outcome.reward
            after = env.observe()
            captures += 1
            _age(after,_clock())
            if after.captured_at < last_capture:
                raise ValueError("Observation timestamps out of order")
            last_capture = after.captured_at
            rec.event("action_result",step=actions-1,after=rec.frame(after),reward=outcome.reward,
                      reward_source="native",terminal=terminal,geometry=after.geometry)
            if terminal or actions >= max_actions:
                stop = "terminal" if terminal else "action budget"
                break
        def stats(values):
            return dict(mean=round(sum(values)/len(values),3),maximum=round(max(values),3)) if values else None
        result = dict(session=rec.id,ticks=ticks,actions=actions,captures=captures,changed_frames=changed,
                      stale_skips=stale,changed_skips=missed,no_unique_action=unmatched,
                      reward=total if known else None,unknown_rewards=unknown,terminal=terminal,
                      elapsed_seconds=round(_clock()-start,3),decision_ms=stats(decision_ms),
                      capture_to_dispatch_ms=stats(latency),stop=stop,model_calls=0,http_requests=0,promotion=False)
        rec.event("session_end",steps=actions,**{k:v for k,v in result.items() if k != "session"})
        return result
    except BaseException as exc:
        if rec is not None:
            try:
                rec.event("session_error",error_type=type(exc).__name__)
            except Exception:
                pass
        raise
    finally:
        env.close()
