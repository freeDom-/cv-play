"""Bounded continuous offline supervision through the existing input broker.

Only a registered in-process offline adapter may be reset automatically, and
only after a completed native terminal observation. No desktop reset, remote
reasoning, inferred rewards, implicit learning, or promotion.
"""
from pathlib import Path
import json
import math
import time
import uuid

from .actions import capabilities_for
from .hybrid import run_hybrid
from .knowledge_library import environments
from .reactive import freeze
from .replay import _read
from .storage import Recording
from .live_storage_admission import batch_boundary
from .visual_exploration import VisualExplorer
from .live_diagnostics import context,record_failure

MAX_EPISODES=8
MAX_SECONDS=120
MAX_ACTIONS=256
EPISODE_SECONDS=30
EPISODE_ACTIONS=32
START_SEED=60000


def validate_limits(seconds,episodes,actions):
    if (type(seconds) is not int or not 1<=seconds<=MAX_SECONDS or
            type(episodes) is not int or not 1<=episodes<=MAX_EPISODES or
            type(actions) is not int or not 1<=actions<=MAX_ACTIONS):
        raise ValueError("Invalid continuous offline budget")


def _native_terminal(recording,report):
    events=[json.loads(line) for line in _read(recording.path/"events.jsonl",4*1024*1024).splitlines()]
    outcomes=[e for e in events if e["event"]=="action_result"]
    requests=[e for e in events if e["event"]=="action_request"]
    return (report["terminal"] is True and report["stop"]=="terminal"
            and report["actions"]>0 and len(outcomes)==len(requests)==report["actions"]
            and all(type(e.get("step")) is int and e["step"]==i and
                    e.get("reward_source")=="native" and type(e.get("reward")) in (int,float)
                    and math.isfinite(e["reward"]) and e.get("terminal") is (i==len(outcomes)-1)
                    for i,e in enumerate(outcomes))
            and all(type(e.get("step")) is int and e["step"]==i for i,e in enumerate(requests))
            and sum(e["reward"] for e in outcomes)==report["reward"])


def run(profile,game,*,authorize=False,seconds=30,episodes=4,actions=64,
        skills=(),cancelled=None,preview=None,progress=None,workflow="cli",admission=None):
    if authorize is not True:
        raise ValueError("Explicit continuous offline authorization required")
    validate_limits(seconds,episodes,actions)
    factories=environments()
    if type(game) is not str or game not in factories or game=="windows":
        raise ValueError("Continuous supervision requires a registered offline adapter")
    if any(fn is not None and not callable(fn) for fn in (cancelled,preview,progress,admission)):
        raise ValueError("Invalid continuous supervision callbacks")
    factory=factories[game]
    caps=capabilities_for(factory)
    profile.check_environment(game)
    # Scope is pinned before any environment construction.
    profile.bind_environment(game)
    catalog=freeze(skills,caps) if skills else ()
    root=Path(profile.root)
    if root.is_symlink() or (root/"sessions").is_symlink():
        raise ValueError("Continuous recording path must be local")
    metadata=context(environment=game,workflow=workflow,mode="continuous",network_authorized=False)
    batch=uuid.uuid4().hex
    start=time.monotonic()
    deadline=start+seconds
    reports=[]
    total=0
    latched=False
    stop="episode budget"

    def stopping():
        nonlocal latched
        latched=latched or bool(cancelled and cancelled())
        return latched or time.monotonic()>=deadline

    for index in range(episodes):
        if stopping():
            stop="cancelled" if latched else "deadline"
            break
        if total>=actions:
            stop="action budget"
            break
        remaining=min(EPISODE_SECONDS,deadline-time.monotonic())
        if remaining<.1:
            stop="deadline"
            break
        if not batch_boundary(admission,episodes-index,stopping,
                completed_sessions=[row['session'] for row in reports],actions=total):
            stop="cancelled" if latched else "deadline"
            break
        env=factory()
        handed_off=False
        try:
            if type(env) is not factory or capabilities_for(env)!=caps:
                raise ValueError("Continuous environment capability scope differs")
            if stopping():
                stop="cancelled" if latched else "deadline"
                break
            seed=START_SEED+index
            env.reset(seed)
            if progress is not None:
                progress(stage="continuous-episode",episode=index+1,actions=total)
            remaining=min(EPISODE_SECONDS,deadline-time.monotonic())
            if stopping() or remaining<.1:
                stop="cancelled" if latched else "deadline"
                break
            recording=Recording(root,terminal_reserve=8192)
            recording.event("session_context",**metadata,batch_id=batch,episode=index+1,seed=seed)
            policy=None if catalog else VisualExplorer(caps)
            handed_off=True
        finally:
            if not handed_off:
                env.close()
        def show(obs,count):
            if preview is not None:
                preview(obs,total+count)
        try:
            report=run_hybrid(env,catalog,lambda obs:None,
                seconds=remaining,max_actions=min(EPISODE_ACTIONS,actions-total),
                max_requests=0,max_age_ms=500,cancelled=stopping,
                expected_capabilities=caps,recording=recording,preview=show,
                local_policy=policy)
            report.update(schema_version=metadata["schema_version"],network_authorized=False,http_requests=0,
                          native_delivery_verified=False,game_learning_verified=False)
            recording.event("session_end",steps=report["actions"],**report)
        except InterruptedError as exc:
            record_failure(recording,exc,stage="continuous_scheduler",context=metadata)
            # A request without an outcome is not complete evidence; do not
            # guess its action count or permit a subsequent reset.
            return dict(game=game,episodes=reports,actions=None,
                        completed_actions=total,stop="interrupted recording",
                        incomplete_session=recording.id,recording_complete=False,
                        native_desktop=False,automatic_promotion=False)
        except BaseException as exc:
            record_failure(recording,exc,stage="continuous_scheduler",context=metadata)
            raise
        total+=report["actions"]
        verified_terminal=_native_terminal(recording,report)
        reports.append(dict(seed=seed,session=recording.id,verified_native_terminal=verified_terminal,**report))
        if progress is not None:
            progress(stage="continuous-episode-complete",episode=index+1,actions=total)
        if stopping():
            stop="cancelled" if latched else "deadline"
            break
        if total>=actions:
            stop="action budget"
            break
        # A nonterminal/stale/uncertain/no-action stop is not a reset signal.
        if not verified_terminal:
            stop="nonterminal or uncertain episode stop"
            break
    return dict(game=game,episodes=reports,actions=total,stop=stop,batch_id=batch,
                recording_complete=True,native_desktop=False,
                automatic_promotion=False,holdout_evaluated=False,
                elapsed_seconds=time.monotonic()-start)
