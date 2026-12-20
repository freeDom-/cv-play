"""Opt-in native hybrid gameplay with an independent cooperative watchdog."""
import threading
import time

from .actions import ActionCapabilities
from .hybrid import run_hybrid
from .integration import stop_requested
from .reactive import freeze
from .storage import Recording
from .watchdog import Watchdog
from .live_diagnostics import context,record_failure
from .native_backend import get_native_backend


def supported():
    return get_native_backend("windows").supported()


def run_native_hybrid(profile, hwnd, caps, skills, *, goal, authorize=False,
                      model=None, authorize_model=False, objective=None,
                      seconds=10, interval_ms=50, max_age_ms=500,
                      max_actions=20, max_requests=10, watchdog_ms=3000,
                      preview_only=False, stop_event=None, preview=None, expected_identity=None,
                      local_policy=None, max_reasoning_age_ms=None, reasoning_join_timeout=1, status=None, workflow="cli", session_mode=None, settle_ms=0, model_intent="play", turn_region=None, model_history=False, fallback_after=0, revalidation="exact", request_window_ms=0, capture_region=None, remember_controls=False, environment="windows", paired_control_probe=None, record_host_call_timing=False):
    """No automatic learning: native desktop rewards are unknown.

    Only explicitly selected frames go to an explicitly authorized endpoint.
    Operator-provided catalog playback and proxy observations are not proof of
    game learning or human demonstration capture.
    """
    backend=get_native_backend(environment)
    if authorize is not True or type(authorize_model) is not bool or authorize_model != (model is not None):
        raise ValueError("Explicit window and model authorizations required")
    if (type(record_host_call_timing) is not bool or record_host_call_timing and
            (workflow != "cli" or preview_only or paired_control_probe is not None or
             local_policy is None or model is not None or session_mode not in (None, "explore"))):
        raise ValueError("Host-call timing is only supported by standalone native Explore")
    if type(hwnd) is not int or not 1<=hwnd<=2**64-1 or type(caps) is not ActionCapabilities or not (caps.keys or caps.extended):
        raise ValueError("Invalid native window or capabilities")
    backend.target_metadata(hwnd,expected_identity)
    if environment!="windows" and expected_identity is None:
        raise ValueError("Explicit native window identity required")
    left_click="click" in caps.extended and "left" in caps.buttons
    if model_intent=="menu" and not (caps.keys or left_click):
        raise ValueError("Menu navigation requires authorized keys or left click")
    if revalidation in ("guarded_menu_edges","guarded_menu_dialog") and not left_click:
        raise ValueError("Guarded menu revalidation requires authorized left click")
    turns = model_intent == "turns"
    if turns:
        from .live_revalidation import turn_bounds
        turn_region = turn_bounds(turn_region)
        if (caps != ActionCapabilities((), ("click",), ("left",)) or capture_region is not None
                or revalidation != "guarded_turn" or max_actions > 3 or max_requests > 3):
            raise ValueError("Invalid turn control scope")
    elif turn_region is not None or revalidation == "guarded_turn":
        raise ValueError("Invalid turn control scope")
    if revalidation!="exact" and model_intent!="menu" and not turns:
        raise ValueError("Guarded revalidation is menu-only")
    if model_intent not in ("play","menu","turns") or (model_intent in ("menu","turns") and (model is None or skills or not model_history)):
        raise ValueError("Invalid native model intent")
    if not isinstance(goal,str) or not goal.strip() or len(goal)>1000:
        raise ValueError("Invalid native gameplay goal")
    if (type(settle_ms) is not int or not 0<=settle_ms<=1000 or
            type(seconds) not in (int,float) or not .1 <= seconds <= 120 or
            type(interval_ms) is not int or not 10 <= interval_ms <= 1000 or
            type(max_age_ms) is not int or not 10 <= max_age_ms <= 1000 or
            type(max_actions) is not int or not 1 <= max_actions <= 256 or
            type(max_requests) is not int or not 0 <= max_requests <= 256 or
            type(watchdog_ms) is not int or not 2000 <= watchdog_ms <= 10000):
        raise ValueError("Invalid native gameplay limits")
    from .capture_region import validate_region
    capture_region=validate_region(capture_region)
    if capture_region is not None and (skills or objective is not None):
        raise ValueError("Cropped native sessions cannot reuse full-frame catalogs or objectives")
    frozen = freeze(skills,caps) if skills else ()
    if (type(preview_only) is not bool or (stop_event is not None and not isinstance(stop_event,threading.Event)) or
            (preview is not None and not callable(preview)) or (preview_only and (frozen or model is not None))):
        raise ValueError("Invalid native preview or stop options")
    if local_policy is not None:
        from .visual_exploration import VisualExplorer, MAX_SECONDS, MAX_ACTIONS
        if (type(local_policy) is not VisualExplorer or local_policy.caps != caps or
                (set(caps.extended)-{"hold"} if local_policy.adaptive else caps.extended) or caps.buttons or not caps.keys or "f12" in caps.keys or
                local_policy.started or local_policy.actions or local_policy.hints is not None or frozen or model is not None or preview_only or
                objective is not None or max_requests or seconds > MAX_SECONDS or max_actions > MAX_ACTIONS
                or not backend.valid_identity(expected_identity)):
            raise ValueError("Native exploration requires an exact window identity and key-only scope (optional authorized holds in adaptive mode)")
    if type(remember_controls) is not bool or remember_controls and (local_policy is None or not local_policy.adaptive):
        raise ValueError("Persistent native control observations require explicit adaptive exploration")
    if paired_control_probe is not None:
        from .windows_control_probe import FirstWindowsControlProbe, WindowsControlProbe
        if (type(paired_control_probe) is not WindowsControlProbe or environment != "windows"
                or local_policy is None or preview_only or session_mode not in (None, "explore")
                or max_actions != 1 or max_requests or model is not None or objective is not None
                or caps.extended or remember_controls or settle_ms):
            raise ValueError("Paired control probe requires one authorized Windows tap exploration without learning")
    if not preview_only and not frozen and local_policy is None and (model is None or max_requests == 0):
        raise ValueError("A local catalog or authorized model is required")
    if environment=="windows":
        if not supported():
            raise RuntimeError("Native Windows Python is required")
    elif not backend.supported():
        raise RuntimeError("Selected native backend is unavailable")
    profile.check_environment(environment)
    profile.bind_environment(environment)
    memory=None
    prior={}
    prior_status=None
    from .models import OpenAIModel
    recording = Recording(profile.root,terminal_reserve=8192)
    env=None
    stage="native_setup"
    metadata=None
    try:
        identity=expected_identity
        metadata=context(environment=environment,workflow=workflow,
            mode=session_mode or ("preview" if preview_only else "explore" if local_policy is not None else "model" if model is not None else "play"),
            network_authorized=authorize_model,window=backend.target_metadata(hwnd,identity),model=model)
        if model is not None:
            metadata["model_intent"]=model_intent
            if turns:
                metadata["turn_region"]=turn_region
            metadata["revalidation"]=revalidation
            metadata["request_window_ms"]=request_window_ms
        if capture_region is not None:
            metadata["capture_region"]=capture_region
        if remember_controls:
            metadata["remember_controls"]=True
        if paired_control_probe is not None:
            metadata["paired_control_probe"]=True
        recording.event("session_context",**metadata)
        if remember_controls:
            stage="native_control_load"
            from .native_control_memory import ControlMemory
            memory=ControlMemory(profile,caps,capture_region,environment=environment)
            prior_status=memory.inspect()
            prior=prior_status["observations"]
            local_policy.set_control_hints(prior)
            recording.event("control_observations_loaded",**prior_status)
        stage="native_setup"
        with Watchdog(timeout_ms=watchdog_ms) as monitor:
            monitor.pulse()
            extra={}
            if stop_event is not None:
                extra["external_stop"]=stop_event
            if expected_identity is not None:
                extra["expected_identity"]=expected_identity
            if preview_only:
                extra["capture_only"]=True
            if capture_region is not None:
                extra["capture_region"]=capture_region
            if turns and environment=="windows":
                extra["fast_png"]=True
            env = backend.open(hwnd,caps,stop_file=monitor.stop_file,**extra)
            # The backend has revalidated the identity on the owner thread.
            # Include the observed PID/TID even for CLI sessions without an explicit expected identity.
            try:
                actual=backend.observed_identity(env)
                if actual is not None:
                    metadata["target_window"]=backend.target_metadata(hwnd,actual)
                    recording.event("native_target",target_window=metadata["target_window"])
            except BaseException:
                env.close()
                raise
            last = 0.
            def cancelled():
                nonlocal last
                if stop_event is not None and stop_event.is_set():
                    monitor.request_stop()
                    return True
                if monitor.stopped():
                    return True
                now = time.monotonic()
                if now-last >= .1:
                    try:
                        monitor.pulse()
                    except InterruptedError:
                        return True
                    last = now
                return False
            def timing_interrupted():
                # Do not pulse, stop or latch the watchdog merely for metadata.
                try:
                    return (stop_event is not None and stop_event.is_set()) or stop_requested(monitor.stop_file)
                except OSError:
                    return True

            timing_options = ({"record_host_call_timing": True, "_host_timing_interrupted": timing_interrupted}
                              if record_host_call_timing else {})
            def decide(obs,history=None):
                if model is None or (max_reasoning_age_ms is not None and model.calls>=model.max_calls):
                    return None
                if turns:
                    decision=model.decide_turn(obs,caps,history or [],turn_region)
                elif model_intent=="menu":
                    decision=model.decide_menu(obs,caps,history or [])
                elif caps.extended:
                    decision = model.decide_action(obs,caps,history or [],goal)
                else:
                    decision = model.decide(obs,caps.keys,history or [],goal)
                return decision.action
            def capture_preview(obs,actions):
                diagnostics=getattr(env,"capture_diagnostics",lambda:None)()
                if diagnostics is not None and hasattr(preview,"capture_status"):
                    preview.capture_status(diagnostics)
                if preview is not None:
                    preview(obs,actions)
            stage="native_scheduler"
            probe = (None if paired_control_probe is None else
                     FirstWindowsControlProbe(env,profile,paired_control_probe))
            paired_options = {} if probe is None else {"paired_control_probe": probe}
            report = run_hybrid(env,frozen,decide,seconds=seconds,interval_ms=interval_ms,
                                max_age_ms=max_age_ms,max_actions=max_actions,
                                max_requests=max_requests if model is not None else 0,
                                cancelled=cancelled,expected_capabilities=caps,
                                recording=recording,objective=objective,preview=capture_preview if preview is not None else None,local_policy=local_policy,
                                max_reasoning_age_ms=max_reasoning_age_ms,reasoning_join_timeout=reasoning_join_timeout,status=status,settle_ms=settle_ms,model_history=model_history,
                                stop_on_abstain=model_intent in ("menu","turns"),turn_region=turn_region,fallback_after=fallback_after,
                                revalidation=revalidation,request_window_ms=request_window_ms,
                                live_model=model if isinstance(model,OpenAIModel) else None,
                                native_history=model_intent=="menu",session_mode=metadata["mode"],
                                reasoning_capture_ms=(500 if model_intent in ("menu","turns") else 250) if isinstance(model,OpenAIModel) else 0,
                                **paired_options,**timing_options)
            stage="watchdog_cleanup"
            watchdog_stopped = monitor.stopped()
        capture=getattr(env,"capture_diagnostics",lambda:None)()
        if capture is not None:
            report["capture"]=capture
        report.update(schema_version=metadata["schema_version"],session=recording.id,watchdog_stop=watchdog_stopped,
                      network_authorized=authorize_model,
                      http_requests=getattr(model,"calls",0) if model is not None else 0,
                      native_delivery_verified=False,game_learning_verified=False)
        if max_reasoning_age_ms is not None and model is not None:
            report.update(model_intent=model_intent,model=model.model,reasoning_effort=model.reasoning_effort,
                          reasoning_backend=model.reasoning_backend)
        if isinstance(model,OpenAIModel):
            report["model_telemetry"]=model.telemetry()
        if memory is not None:
            summary=local_policy.control_summary()
            interrupted=report["stop"]=="cancelled" or watchdog_stopped or (stop_event is not None and stop_event.is_set())
            reason=("interrupted" if interrupted else "incomplete_action_pairs" if report["actions"]!=local_policy.actions
                    else "no_tap_observations" if not summary else None)
            eligible=reason is None
            report["control_observations"]=dict(prior=prior,session_counts=summary,commit_eligible=eligible,
                skip_reason=reason,matching_prior_sessions=prior_status["matching_sessions"],
                profile_prior_sessions=prior_status["profile_sessions"],prior_eligible_keys=prior_status["eligible_keys"],
                causal=False,reward_inferred=False,promotion=False)
        if probe is not None:
            cancel_pending = watchdog_stopped or (stop_event is not None and stop_event.is_set())
            reason = probe.check_recording_stop(recording,cancelled=cancel_pending)
            if reason is not None:
                report.update(stop=reason,paired_control_probe=probe.status)
        timing_completion = {}
        if record_host_call_timing:
            # Finalization can notice a stop that landed after the last result
            # or visual-effect append, even on an ordinary action-budget exit.
            # The watchdog status above predates its normal sentinel/cleanup;
            # sample the external Event here without changing runtime stop state.
            timing_completion["host_call_timing_eligible"] = (
                not watchdog_stopped and report["stop"] not in ("cancelled", "interrupted") and
                (stop_event is None or not stop_event.is_set()))
        recording.event("session_end",steps=report["actions"],**timing_completion,
                        **{k:v for k,v in report.items() if k!="session"})
        if memory is not None:
            # Commit only after the terminal recording has been written successfully.
            # A failed persistence operation must not invalidate an already complete trace.
            import sqlite3
            observations=report["control_observations"]
            observations["persistence"]="skipped"
            if eligible:
                try:
                    observations["persistence"]=memory.commit(recording.id,summary)
                except (sqlite3.Error,OSError,ValueError) as exc:
                    observations["persistence"]="failed"
                    observations["persistence_error"]=("database" if isinstance(exc,sqlite3.Error) else
                                                       "storage" if isinstance(exc,OSError) else "invalid_evidence")
        return report
    except BaseException as exc:
        record_failure(recording,exc,stage=stage,context=metadata,
            capture=getattr(env,"capture_diagnostics",lambda:None)(),
            dispatch=getattr(env,"dispatch_diagnostics",lambda:None)(),model=model)
        raise
