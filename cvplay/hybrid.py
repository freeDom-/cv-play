"""Bounded hybrid proposals with owner-thread capture and action dispatch."""
from dataclasses import dataclass
from collections import deque,Counter
from copy import deepcopy
import threading
import time

from .actions import capabilities_for, action_dict
from .capture_stream import LatestFrame
from .reactive import freeze, propose, MAX_TICKS
from .live_revalidation import MAX_REQUEST_TIMEOUT, match_observation


@dataclass(frozen=True)
class Proposal:
    frame: object
    action: object
    generation: int


class DispatchInterrupted(InterruptedError):
    """Recorded request refused before any native input was admitted."""
    def __init__(self,reason):
        if reason not in ("deadline","cancelled","proposal_age","capture_age"):
            raise ValueError("Invalid dispatch refusal reason")
        super().__init__("Recorded proposal cancelled or stale before dispatch")
        self.reason=reason


class Reasoner:
    """One outstanding request and one result; never holds an environment."""
    def __init__(self, decide, *, with_history=False):
        if not callable(decide):
            raise ValueError("Invalid reasoning callback")
        self.decide = decide
        self.with_history=with_history
        self.condition = threading.Condition()
        self.pending = None
        self.result = None
        self.busy = False
        self.closed = False
        self.failure = None
        self.failure_reported = False
        self.requests = 0
        self.thread = threading.Thread(target=self._run, daemon=True, name="cv-play-reasoner")
        self.thread.start()

    def submit(self, frame, generation, history=()):
        with self.condition:
            if self.failure:
                self.failure_reported = True
                raise RuntimeError("Reasoning worker failed") from self.failure
            if self.closed or self.busy or self.pending is not None or self.result is not None:
                return False
            self.pending = (frame, generation, deepcopy(list(history)) if self.with_history else None)
            self.requests += 1
            self.condition.notify()
            return True

    def poll(self):
        with self.condition:
            if self.failure:
                self.failure_reported = True
                raise RuntimeError("Reasoning worker failed") from self.failure
            result, self.result = self.result, None
            return result

    def idle(self):
        with self.condition:
            return not self.busy and self.pending is None and self.result is None

    def waiting(self):
        with self.condition:
            return (self.busy or self.pending is not None) and self.result is None and self.failure is None

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.pending is not None)
                if self.closed:
                    return
                frame, generation, history = self.pending
                self.pending = None
                self.busy = True
            try:
                action = self.decide(frame.observation,history) if self.with_history else self.decide(frame.observation)
            except BaseException as exc:
                with self.condition:
                    self.failure = exc
                    self.busy = False
                    self.condition.notify_all()
                return
            with self.condition:
                self.busy = False
                if not self.closed:
                    self.result = Proposal(frame, action, generation)
                self.condition.notify_all()

    def stop(self, timeout=1, *, discard=False):
        with self.condition:
            self.closed = True
            self.pending = self.result = None
            self.condition.notify_all()
        self.thread.join(timeout)
        if self.thread.is_alive():
            if discard:
                return False
            raise TimeoutError("Reasoning callback still running; no input authority")
        if self.failure is not None and not self.failure_reported and not discard:
            self.failure_reported = True
            raise RuntimeError("Reasoning worker failed") from self.failure
        return True


def run_hybrid(env, skills, decide, *, seconds=5, interval_ms=30,
               max_age_ms=100, max_actions=32, max_requests=32, cancelled=None,
               expected_capabilities=None, recording=None, objective=None, preview=None,
               local_policy=None, max_reasoning_age_ms=None, reasoning_join_timeout=1, status=None, settle_ms=0, model_history=False, stop_on_abstain=False, fallback_after=0, revalidation="exact", turn_region=None, request_window_ms=0, reward_policy=None, live_model=None, native_history=False, reasoning_capture_ms=0, session_mode=None, paired_control_probe=None, _route_qualification=None, record_host_call_timing=False, _host_timing_interrupted=None,
               _measure_frozen_moving_latency=False):
    """Experimental supervised scheduler. Callback receives only immutable pixels.

    Exact fresh-frame and generation checks precede owner-thread dispatch.
    A late callback cannot dispatch or modify the environment. No learning,
    or automatic promotion; caller must use a trusted callback. Optional recording
    and visual proxy diagnostics are owner-thread only.
    """
    from .session_telemetry import SessionTelemetry
    telemetry=SessionTelemetry()
    worker = None
    stage="scheduler_setup"
    primary_error=None
    live_budget_bound=False
    report=None
    start=None
    reasoning_wait_skips=0
    generation=ticks=local_actions=reasoning_actions=0
    native_dispatch=None
    mailbox = LatestFrame()
    try:
        if (type(seconds) not in (int,float) or not .1 <= seconds <= 120 or
                type(interval_ms) is not int or not 10 <= interval_ms <= 1000 or
                type(reasoning_capture_ms) is not int or not 0<=reasoning_capture_ms<=1000 or
                (session_mode is not None and session_mode not in ("preview","play","model","explore","hybrid","continuous","learn","evaluate")) or
                type(max_age_ms) is not int or not 10 <= max_age_ms <= 1000 or
                type(max_actions) is not int or not 1 <= max_actions <= 256 or
                type(max_requests) is not int or not 0 <= max_requests <= 256 or
                (cancelled is not None and not callable(cancelled)) or
                (preview is not None and not callable(preview)) or
                (status is not None and not callable(status)) or
                type(settle_ms) is not int or not 0<=settle_ms<=1000 or
                type(model_history) is not bool or type(stop_on_abstain) is not bool or
                type(fallback_after) is not int or not 0<=fallback_after<=8 or
                (stop_on_abstain and (not model_history or skills or local_policy is not None)) or
                (fallback_after and not model_history) or
                revalidation not in ("exact","guarded_menu_edges","guarded_menu_dialog","guarded_turn") or
                (revalidation=="guarded_turn") != (turn_region is not None) or
                (revalidation!="exact" and (not model_history or not stop_on_abstain or skills or local_policy is not None)) or
                type(request_window_ms) is not int or not 0<=request_window_ms<=(MAX_REQUEST_TIMEOUT+2)*1000 or
                (request_window_ms and not max_requests) or
                ((model_history or stop_on_abstain or fallback_after) and (not max_requests or recording is None)) or
                (max_reasoning_age_ms is not None and (type(max_reasoning_age_ms) is not int or
                 not max_age_ms <= max_reasoning_age_ms <= 30000)) or
                type(reasoning_join_timeout) not in (int,float) or not 1 <= reasoning_join_timeout <= MAX_REQUEST_TIMEOUT+4):
            raise ValueError("Invalid hybrid limits")
        if (type(record_host_call_timing) is not bool or
                (record_host_call_timing and (recording is None or session_mode != "explore" or not callable(_host_timing_interrupted)
                 or local_policy is None or paired_control_probe is not None or _route_qualification is not None
                 or reward_policy is not None or skills or max_requests or live_model is not None)) or
                (not record_host_call_timing and _host_timing_interrupted is not None)):
            raise ValueError("Host-call timing requires a standalone recorded native Explore session")
        if _route_qualification is not None:
            from .discovery_route_qualification import _QualificationGame, _QualificationRoute, _reject_reasoning
            if (type(_route_qualification) is not _QualificationRoute or type(env) is not _QualificationGame or
                    decide is not _reject_reasoning or session_mode != "evaluate" or
                    skills or max_requests or local_policy is not None or reward_policy is not None or
                    paired_control_probe is not None or recording is not None or objective is not None or
                    preview is not None or status is not None or live_model is not None or
                    model_history or native_history or reasoning_capture_ms or settle_ms or
                    max_reasoning_age_ms is not None or seconds > 2):
                raise ValueError("Invalid fixture-only route qualification scope")
        caps = capabilities_for(env)
        if _route_qualification is not None:
            _route_qualification.start(env, caps, max_actions)
        if paired_control_probe is not None:
            from .paired_control_sampling import SamplingAborted
            from .windows_control_probe import FirstWindowsControlProbe
            if (type(paired_control_probe) is not FirstWindowsControlProbe or paired_control_probe._env is not env
                    or session_mode != "explore" or local_policy is None or max_actions != 1
                    or max_requests or skills or objective is not None or recording is None or caps.extended):
                raise ValueError("Paired control probe requires an existing single-action tap exploration")
        if expected_capabilities is not None and caps != expected_capabilities:
            raise ValueError("Hybrid capability scope changed")
        if objective is not None and recording is None:
            raise ValueError("Visual proxy diagnostics require recording")
        skills = freeze(skills,caps) if skills else ()
        if local_policy is not None:
            from .visual_exploration import VisualExplorer, MAX_ACTIONS, MAX_SECONDS
            if (type(local_policy) is not VisualExplorer or local_policy.caps != caps
                    or local_policy.started or local_policy.actions or skills or max_requests or objective is not None
                    or recording is None or max_actions > MAX_ACTIONS or seconds > MAX_SECONDS):
                raise ValueError("Invalid supervised exploration scope or budget")
            if local_policy.hints is not None:
                from .operator_demonstrations import game_scope
                factory, approved = game_scope(local_policy.hints.game)
                if type(env) is not factory or caps != approved:
                    raise ValueError("Operator hints require the exact registered offline environment")
            local_policy.start()
        if reward_policy is not None:
            from .live_learning import RegionLearner,MAX_EPISODE_ACTIONS,_offline_learning_environments
            if (type(reward_policy) is not RegionLearner or reward_policy.caps!=caps or reward_policy.started or
                    reward_policy.actions or type(env) not in _offline_learning_environments(reward_policy.variant).values() or
                    local_policy is not None or skills or max_requests or objective is not None or
                    recording is None or max_actions>MAX_EPISODE_ACTIONS or seconds>30):
                raise ValueError("Invalid offline reward learning scope or budget")
            reward_policy.start()
            local_policy=reward_policy
        if type(_measure_frozen_moving_latency) is not bool:
            raise ValueError("Invalid frozen Moving latency selection")
        if _measure_frozen_moving_latency:
            from .moving import MovingPuzzle
            if (type(env) is not MovingPuzzle or reward_policy is None or not reward_policy.frozen or
                    reward_policy.variant != "mixed-v2" or session_mode != "play"):
                raise ValueError("Latency sampling requires exact offline frozen Moving Play")
            telemetry=SessionTelemetry(sample_limit=MAX_TICKS)
        if turn_region is not None:
            from .live_revalidation import turn_bounds, turn_indicator
            turn_region = turn_bounds(turn_region)
        worker = Reasoner(decide,with_history=model_history)
        history=deque(maxlen=8)
        if turn_region is not None:
            def history_state(obs, *, remember=False):
                return turn_indicator(obs,turn_region).hex()
        elif native_history and stop_on_abstain:
            from .native_visual_state import NativeVisualStates
            history_states=NativeVisualStates()
            history_state=history_states.identify
        else:
            def history_state(obs, *, remember=False):
                from .novelty import fingerprint
                return fingerprint(obs)
        unchanged_local=0
        fallback_state=None
        fallback_requests=0
        abstentions=0
        repeat_refusals=0
        stale_reasons=Counter()
        revalidated=Counter()
        insufficient_time=0
        start = time.monotonic()
        deadline = start+seconds
        if live_model is not None:
            live_model.start_live_budget(deadline)
            live_budget_bound=True
        generation = ticks = local_actions = reasoning_actions = stale = conflicts = 0
        reward = 0.0
        known = False
        terminal = False
        stop = "deadline"
        latched = False
        dispatch_ages = []
        proposal_ages = []
        last_action = None
        native_dispatch=None
        # Never slow a local policy/catalog. Model-only sessions may monitor
        # at a lower rate while the reasoning worker has no result ready.
        monitor_interval=reasoning_capture_ms if not skills and local_policy is None else 0
        next_monitor=0.
        previous_monitor_digest=None
        initial_digest=None
        call_intervals = None
        clock_fields = {}
        if record_host_call_timing:
            from .host_call_timing import CLOCK, brackets
            call_intervals = {}
            clock_fields = {"host_call_clock": CLOCK}

        def call(kind, fn):
            if call_intervals is None:
                return telemetry.timed(kind, fn)
            return telemetry.timed(kind, fn, clock=time.monotonic, intervals=call_intervals)

        if recording is not None:
            recording.event("configuration",mode="hybrid",action_capabilities=caps.describe(),
                            seconds=seconds,max_age_ms=max_age_ms,max_actions=max_actions,
                            scheduler="hybrid",**clock_fields,
                            **({"session_mode":session_mode} if session_mode is not None else {}),
                            **({"reasoning_capture_ms":monitor_interval} if monitor_interval else {}),
                            max_requests=max_requests,objective=objective.describe() if objective else None,
                            **({"max_reasoning_age_ms":max_reasoning_age_ms} if max_reasoning_age_ms is not None else {}),
                            **({"exploration":reward_policy.policy_name,"learning":not reward_policy.frozen} if reward_policy is not None else
                               {"exploration":"adaptive-native-v3" if local_policy.adaptive else "visual-novelty-v1"} if local_policy is not None else {}),
                            **({"settle_ms":settle_ms} if settle_ms else {}),
                            **({"model_history_limit":8,"stop_on_abstain":stop_on_abstain,"fallback_after":fallback_after,
                                "revalidation":revalidation,"request_window_ms":request_window_ms} if model_history else {}))

        def stopping():
            nonlocal latched
            latched = latched or bool(cancelled and cancelled())
            return latched or time.monotonic() >= deadline

        def reasoning_budget_exhausted():
            # Logical decisions and physical HTTP attempts have separate
            # counters: structured-format fallback/retries can consume the
            # transport budget before the logical proposal budget is spent.
            return worker.requests>=max_requests or (live_model is not None and live_model.calls>=live_model.max_calls)

        def fresh(frame, reasoning=False):
            age = time.monotonic()-frame.observation.captured_at
            limit = max_reasoning_age_ms if reasoning and max_reasoning_age_ms is not None else max_age_ms
            return 0 <= age <= limit/1000

        def compare(before, after, action, allow_guard):
            if allow_guard and revalidation == "guarded_turn":
                return match_observation(before, after, action, turn_region=turn_region, frame_cache=frame_cache)
            if allow_guard and revalidation == "guarded_menu_dialog":
                return match_observation(before, after, action, dialog=True, frame_cache=frame_cache)
            return match_observation(before, after, action,
                                     guarded=allow_guard and revalidation == "guarded_menu_edges")

        def mismatch(proposal, current, *, reasoning, allow_guard=False):
            if proposal.generation!=generation:
                return "generation",None
            if not fresh(proposal.frame,reasoning=reasoning):
                return "proposal_age",None
            if not fresh(current):
                return "capture_age",None
            if proposal.frame.observation.geometry!=current.observation.geometry:
                return "geometry",None
            matched=compare(proposal.frame.observation,current.observation,proposal.action,allow_guard)
            return (None,matched) if matched else ("visual_change",None)

        while ticks < MAX_TICKS and not stopping() and generation < max_actions:
            tick_start = time.monotonic()
            if monitor_interval and worker.waiting() and tick_start<next_monitor:
                reasoning_wait_skips+=1
                # Recheck cancellation/watchdog and ready results at <=50 ms.
                time.sleep(min(.05,next_monitor-tick_start,max(0.,deadline-tick_start)))
                continue
            ticks += 1
            stage="capture"
            frame = mailbox.publish(telemetry.timed("capture",env.observe))
            if monitor_interval:
                changed=previous_monitor_digest is not None and previous_monitor_digest!=frame.digest
                interval=min(150,monitor_interval) if changed else monitor_interval
                next_monitor=time.monotonic()+interval/1000
                previous_monitor_digest=frame.digest
            if status is not None:
                status(elapsed_seconds=round(time.monotonic()-start,3),ticks=ticks,actions=generation,
                       local_actions=local_actions,reasoning_actions=reasoning_actions,
                       reasoning_requests=worker.requests,request_budget=max_requests,
                       stale_skips=stale,conflicts=conflicts,reward=reward if known else None,
                       last_action=last_action,automatic_promotion=False,session_telemetry=telemetry.describe(),
                       **({"reasoning_wait_skips":reasoning_wait_skips} if monitor_interval else {}),
                       **({"model_abstentions":abstentions,"fallback_requests":fallback_requests,"repeat_refusals":repeat_refusals,
                           "stale_reasons":dict(stale_reasons),"revalidated":dict(revalidated),
                           "insufficient_time":insufficient_time} if model_history else {}),
                       **({"native_dispatch":dict(native_dispatch)} if native_dispatch is not None else {}))
            if preview is not None:
                preview(frame.observation,generation)
            if ticks == 1 and recording is not None:
                initial_digest=frame.digest
                capture=getattr(env,"capture_diagnostics",lambda:None)()
                recording.event("initial_observation",frame=recording.frame(frame.observation),
                                geometry=frame.observation.geometry,terminal=False,terminal_source="unknown",
                                **({"capture":capture} if capture is not None else {}))
            if stopping():
                break
            stage="decision"
            frame_cache = {}
            result = worker.poll()
            candidate = None
            local = propose(frame.observation,skills,caps) if skills and fresh(frame) else None
            if fallback_after and fallback_state is not None and frame.digest!=fallback_state:
                fallback_state=None
                unchanged_local=0
            fallback_active=bool(fallback_after and fallback_state==frame.digest and unchanged_local>=fallback_after)
            if fallback_active:
                local=None
            if local_policy is not None and fresh(frame):
                if _measure_frozen_moving_latency:
                    local = telemetry.timed("local_decision",lambda:local_policy.propose(frame.observation,caps))
                else:
                    local = local_policy.propose(frame.observation,caps)
                if local is None:
                    stop = local_policy.reason or "exploration abstained"
                    break
            if _route_qualification is not None:
                if not fresh(frame):
                    stop = "stale route before frame"
                    break
                local = _route_qualification.propose(frame)
                if local is None:
                    stop = _route_qualification.report()["reason"] or "route abstained"
                    break
            if result is not None:
                # A menu abstention cannot dispatch input. Background animation
                # must not turn a stop decision into another billable request.
                if stop_on_abstain and result.action is None:
                    abstentions+=1
                    stop="model abstained"
                    break
                reason,_=mismatch(result,frame,reasoning=True,allow_guard=True)
                if reason:
                    stale += 1
                    stale_reasons[reason]+=1
                elif result.action is not None:
                    caps.authorize(result.action)
                    if stop_on_abstain:
                        current_state=history_state(frame.observation)
                        if any(row.get("state")==current_state and not row.get("coarse_state_changed")
                               and row["action"]==action_dict(result.action) for row in history):
                            repeat_refusals+=1
                            stop="repeated unchanged model action"
                            break
                    candidate = result
                else:
                    abstentions+=1
            if local is not None:
                caps.authorize(local)
                if candidate is not None and candidate.action != local:
                    conflicts += 1
                    candidate = None
                    local = None
                else:
                    candidate = Proposal(frame,local,generation)
            if candidate is None and local is None and not reasoning_budget_exhausted() and fresh(frame):
                if request_window_ms and (deadline-time.monotonic())*1000<request_window_ms:
                    if worker.idle():
                        insufficient_time+=1
                        stop="insufficient time for model request"
                        break
                elif worker.submit(frame,generation,history) and fallback_active:
                    fallback_requests+=1
            if candidate is not None:
                if not stopping():
                    stage="recapture"
                    if call_intervals is not None:
                        call_intervals.clear()
                    check = mailbox.publish(call("recapture",env.observe))
                    reason,validation=mismatch(candidate,check,reasoning=local is None,allow_guard=local is None)
                    if reason is None and local is None and revalidation!="exact":
                        intermediate=compare(frame.observation,check.observation,candidate.action,True)
                        if intermediate is None:
                            reason="visual_change"
                        elif intermediate!="exact":
                            validation=intermediate
                    if reason:
                        stale += 1
                        stale_reasons[reason]+=1
                        if _route_qualification is not None:
                            stop = f"route recapture {reason}"
                            break
                    else:
                        if capabilities_for(env) != caps:
                            raise RuntimeError("Hybrid capability scope changed")
                        caps.authorize(candidate.action)
                        if paired_control_probe is not None:
                            stage="paired_control_prepare"
                            try:
                                prepared = paired_control_probe.prepare(check.observation, initial_digest, stopping, deadline)
                            except SamplingAborted:
                                stop="paired control probe withheld action"
                                break
                            check = mailbox.publish(prepared)
                            reason,validation=mismatch(candidate,check,reasoning=False)
                            if reason:
                                stale+=1
                                stale_reasons[reason]+=1
                                stop="paired control probe withheld stale action"
                                break
                        # Avoid starting a request record when the session is
                        # already finished; still recheck after recording I/O.
                        if stopping():
                            break
                        if recording is not None:
                            recording.event("action_request",step=generation,
                                            before=recording.frame(check.observation),
                                            key=candidate.action.key,action=action_dict(candidate.action),
                                            source="exploration" if local_policy is not None else "skill" if local is not None else "model",
                                            geometry=check.observation.geometry,
                                            **({"decision_policy":"frozen_reward" if reward_policy.frozen else "reward_learning"} if reward_policy is not None else {}),
                                            **({"model_revalidation":validation} if local is None and model_history else {}))
                        if capabilities_for(env) != caps:
                            raise RuntimeError("Hybrid capability scope changed")
                        if paired_control_probe is not None and not stopping():
                            paired_control_probe.verify_before_dispatch()

                        def admission_refusal():
                            return (("cancelled" if latched else "deadline") if stopping() else
                                    "proposal_age" if not fresh(candidate.frame,reasoning=local is None) else
                                    "capture_age" if not fresh(check) else None)

                        refusal = admission_refusal()
                        if refusal is None:
                            now=time.monotonic()
                            dispatch_ages.append((now-(check.observation.captured_at if max_reasoning_age_ms is not None else candidate.frame.observation.captured_at))*1000)
                            if local is None and max_reasoning_age_ms is not None:
                                proposal_ages.append((now-candidate.frame.observation.captured_at)*1000)
                            stage="dispatch"
                            try:
                                if paired_control_probe is None:
                                    outcome = call("dispatch",lambda:env.act(candidate.action))
                                else:
                                    def require_admission():
                                        reason = admission_refusal()
                                        if reason is not None:
                                            raise DispatchInterrupted(reason)

                                    try:
                                        with paired_control_probe.check_dispatch(require_admission):
                                            outcome = telemetry.timed("dispatch",lambda:env.act(candidate.action))
                                    except DispatchInterrupted as exc:
                                        recording.event("action_skipped",step=generation,reason="cancelled or stale before dispatch",
                                                        dispatch_refusal=exc.reason)
                                        raise
                                    try:
                                        paired_control_probe.finish(candidate.action)
                                    except SamplingAborted:
                                        pass  # The existing action still needs its ordinary result.
                            finally:
                                dispatch=getattr(env,"dispatch_diagnostics",lambda:None)()
                                if dispatch is not None:
                                    if native_dispatch is None:
                                        native_dispatch=dict(actions=0,attempted_events=0,accepted_events=0,rejected_events=0,cursor_verified_moves=0,game_delivery_verified=False)
                                    native_dispatch["actions"]+=int(dispatch["completed"])
                                    for field in ("attempted_events","accepted_events","rejected_events","cursor_verified_moves"):
                                        native_dispatch[field]+=dispatch[field]
                                    if recording is not None:
                                        recording.event("native_dispatch",step=generation,**dispatch)
                            generation += 1
                            if local is None and model_history:
                                revalidated[validation]+=1
                            last_action=dict(action=action_dict(candidate.action),
                                source="fixture_route" if _route_qualification is not None else "exploration" if local_policy is not None else "skill" if local is not None else "model")
                            telemetry.action("frozen_reward" if reward_policy is not None and reward_policy.frozen else
                                             "reward_learning" if reward_policy is not None else last_action["source"],outcome)
                            if local is not None:
                                local_actions += 1
                            else:
                                reasoning_actions += 1
                            if outcome.reward is not None:
                                known = True
                                reward += outcome.reward
                            terminal = outcome.terminal
                            if _route_qualification is not None:
                                if stopping():
                                    break
                                stage="post_capture"
                                after_frame = mailbox.publish(telemetry.timed("post_capture", env.observe))
                                if stopping():
                                    break
                                if not fresh(after_frame):
                                    stop = "stale route postcondition"
                                    break
                                if not _route_qualification.postcondition(check, candidate.action, after_frame):
                                    stop = _route_qualification.report()["reason"]
                                    break
                                if _route_qualification.report()["status"] == "complete":
                                    stop = "fixture route complete"
                                    break
                            if recording is not None:
                                stage="post_capture"
                                if settle_ms:
                                    settle_until=min(deadline,time.monotonic()+settle_ms/1000)
                                    while time.monotonic()<settle_until and not stopping():
                                        time.sleep(min(.02,max(0,settle_until-time.monotonic())))
                                after = mailbox.publish(call("post_capture",env.observe)).observation
                                after_name = recording.frame(after)
                                timing_fields = {}
                                if (call_intervals is not None and validation == "exact" and not latched and
                                        check.observation.geometry is not None and
                                        check.observation.geometry == after.geometry and
                                        not _host_timing_interrupted() and time.monotonic() <= deadline):
                                    timing = brackets(call_intervals, start, deadline)
                                    if timing is not None:
                                        timing_fields["host_call_intervals_us"] = timing
                                recording.event("action_result",step=generation-1,
                                                after=after_name,reward=outcome.reward,**timing_fields,
                                                reward_source="native",terminal=terminal,
                                                reward_known=outcome.reward is not None,
                                                reward_authority="environment_outcome" if outcome.reward is not None else "unknown",
                                                learning_staged=reward_policy is not None and not reward_policy.frozen and outcome.reward is not None,
                                                frame_changed=check.digest!=after.digest,visual_causal=False,
                                                geometry=after.geometry)
                                if paired_control_probe is not None:
                                    stage="paired_control_record"
                                    paired_control_probe.record(recording,generation-1)
                                    stopping()
                                    paired_control_probe.check_recording_stop(recording,cancelled=latched)
                                telemetry.effect(check.observation,after)
                                if model_history:
                                    changed=check.digest!=after.digest
                                    entry=dict(step=generation-1,action=action_dict(candidate.action),
                                        source=last_action["source"],before=check.digest,after=after.digest,
                                        frame_changed=changed,reward=outcome.reward,
                                        reward_source="native" if outcome.reward is not None else "unknown",
                                        terminal=terminal,causal=False)
                                    if stop_on_abstain:
                                        state=history_state(check.observation,remember=True)
                                        next_state=history_state(after,remember=True)
                                        if turn_region is not None and state == next_state:
                                            stop="turn control unchanged"
                                            break
                                        entry.update(state=state,coarse_state_changed=state!=next_state)
                                    history.append(entry)
                                    if fallback_after:
                                        if local is not None and not changed:
                                            unchanged_local=unchanged_local+1 if fallback_state==after.digest else 1
                                            fallback_state=after.digest
                                        elif changed:
                                            unchanged_local=0
                                            fallback_state=None
                                if local_policy is not None:
                                    effect = (reward_policy.observe(check.observation,candidate.action,after,outcome) if reward_policy is not None else
                                              local_policy.observe(check.observation,candidate.action,after))
                                    recording.event("visual_effect",step=generation-1,**effect)
                                if _measure_frozen_moving_latency:
                                    telemetry.record_duration("completed_tick",tick_start,time.monotonic())
                                if objective is not None and outcome.reward is None and not outcome.terminal:
                                    proxy = objective.assess(check.observation,after,outcome)
                                    recording.event("objective_diagnostic",step=generation-1,
                                                    reward=proxy.reward,terminal=proxy.terminal,
                                                    reward_source="visual_proxy_diagnostic",
                                                    native_evidence=False)
                            if terminal:
                                stop = "terminal"
                                break
                        elif _route_qualification is not None:
                            stop = f"route admission {refusal}"
                            break
                        elif recording is not None:
                            # Do not let an unpaired request masquerade as a
                            # complete action trajectory in later analysis.
                            recording.event("action_skipped",step=generation,reason="cancelled or stale before dispatch",
                                            dispatch_refusal=refusal)
                            raise DispatchInterrupted(refusal)
            if ((max_reasoning_age_ms is not None or fallback_active) and max_requests>0 and candidate is None and local is None
                    and reasoning_budget_exhausted() and worker.idle()):
                stop = "reasoning budget"
                break
            if generation >= max_actions:
                stop = "action budget"
                break
            remaining = min(interval_ms/1000-(time.monotonic()-tick_start),deadline-time.monotonic())
            if remaining > 0:
                time.sleep(remaining)
        if ticks >= MAX_TICKS and stop == "deadline" and time.monotonic() < deadline:
            stop = "tick budget"
        if paired_control_probe is not None:
            stopping()
            stop = paired_control_probe.check_recording_stop(recording,cancelled=latched) or stop
        if latched:
            stop = "cancelled"
        if _route_qualification is not None:
            _route_qualification.stop(stop)
        report = dict(actions=generation,local_actions=local_actions,
                    reasoning_actions=reasoning_actions,reasoning_requests=worker.requests,
                    ticks=ticks,stale_skips=stale,conflicts=conflicts,terminal=terminal,
                    reward=reward if known else None,stop=stop,
                    elapsed_seconds=time.monotonic()-start,promotion=False,session_telemetry=telemetry.describe(),
                    **({"route_qualification":_route_qualification.report()} if _route_qualification is not None else {}),
                    **({"paired_control_probe":paired_control_probe.status} if paired_control_probe is not None else {}),
                    **({"reasoning_wait_skips":reasoning_wait_skips} if monitor_interval else {}),
                    **({"native_dispatch":native_dispatch} if native_dispatch is not None else {}),
                    **({"model_abstentions":abstentions,"fallback_requests":fallback_requests,"repeat_refusals":repeat_refusals,
                        "stale_reasons":dict(stale_reasons),"revalidated":dict(revalidated),
                        "insufficient_time":insufficient_time} if model_history else {}),
                    **({"learning":reward_policy.report()} if reward_policy is not None else
                       {"exploration":local_policy.report()} if local_policy is not None else {}),
                    **({"model_proposal_age_ms":None if not proposal_ages else dict(mean=sum(proposal_ages)/len(proposal_ages),maximum=max(proposal_ages))} if max_reasoning_age_ms is not None else {}),
                    capture_to_dispatch_ms=None if not dispatch_ages else dict(
                        mean=sum(dispatch_ages)/len(dispatch_ages),maximum=max(dispatch_ages)))
        if _measure_frozen_moving_latency:
            report["latency_samples_ms"] = telemetry.samples
        return report
    except BaseException as exc:
        primary_error=exc
        exc._cvplay_live_progress=dict(stage=stage,actions=generation,ticks=ticks,local_actions=local_actions,
            reasoning_actions=reasoning_actions,reasoning_requests=worker.requests if worker is not None else 0,
            native_dispatch=native_dispatch,session_telemetry=telemetry.describe(),reasoning_wait_skips=reasoning_wait_skips)
        raise
    finally:
        # Preserve the primary failure if cleanup also fails. Attempt every
        # cleanup independently and never replace the action/capture diagnosis
        # with a secondary worker shutdown error.
        primary=primary_error
        cleanup=[]
        operations=[]
        if live_budget_bound:
            operations.append(("model_budget_cleanup",live_model.stop_live_budget))
        operations.extend([("mailbox_cleanup",mailbox.close),("environment_cleanup",env.close)])
        def stop_worker():
            if live_budget_bound:
                # A detached worker has immutable pixels only; its result is discarded.
                joined=worker.stop(timeout=min(.1,reasoning_join_timeout),discard=True)
                if report is not None:
                    report["reasoner_detached"]=not joined
                if primary is not None:
                    primary._cvplay_live_progress["reasoner_detached"]=not joined
            else:
                worker.stop(timeout=reasoning_join_timeout)
        if worker is not None:
            operations.append(("reasoner_cleanup",stop_worker))
        for cleanup_stage,operation in operations:
            try:
                operation()
            except BaseException as exc:
                cleanup.append((cleanup_stage,exc))
        if start is not None:
            elapsed=time.monotonic()-start
            if report is not None:
                report["elapsed_seconds"]=elapsed
            if primary is not None:
                primary._cvplay_live_progress["elapsed_seconds"]=elapsed
        if cleanup:
            target=primary if primary is not None else cleanup[0][1]
            progress=getattr(target,"_cvplay_live_progress",None)
            if progress is None:
                progress=dict(stage=cleanup[0][0],actions=generation,ticks=ticks,
                              local_actions=local_actions,reasoning_actions=reasoning_actions,
                              reasoning_requests=worker.requests if worker is not None else 0,
                              native_dispatch=native_dispatch,session_telemetry=telemetry.describe())
                target._cvplay_live_progress=progress
            progress["cleanup_errors"]=[dict(stage=name,error_type=type(exc).__name__) for name,exc in cleanup]
            if primary is None:
                raise target
