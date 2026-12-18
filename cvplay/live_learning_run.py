"""Explicit offline training through the supervised owner-thread scheduler."""
from pathlib import Path
import time
import uuid

from .actions import capabilities_for
from .continuous_play import validate_limits,EPISODE_SECONDS,EPISODE_ACTIONS
from .hybrid import run_hybrid
from .live_diagnostics import context,record_failure
from .live_learning import LearningLedger,_offline_learning_environments
from .storage import Recording
from .live_storage_admission import batch_boundary


def run(profile,game,*,authorize=False,authorize_learning=False,seconds=60,episodes=4,actions=64,
        cancelled=None,preview=None,progress=None,workflow="cli",admission=None,initial_seed=None,variant="relative-v1"):
    if authorize is not True or authorize_learning is not True:
        raise ValueError("Explicit offline learning authorization required")
    validate_limits(seconds,episodes,actions)
    factories=_offline_learning_environments(variant,workflow=workflow)
    if type(game) is not str or game not in factories:
        raise ValueError("Live learning requires a registered offline pointer game")
    if any(fn is not None and not callable(fn) for fn in (cancelled,preview,progress,admission)):
        raise ValueError("Invalid live learning callbacks")
    factory=factories[game]
    caps=capabilities_for(factory)
    root=Path(profile.root)
    if any(p.is_symlink() for p in (root,root/"sessions",root/"knowledge.sqlite3",
                                     root/"knowledge.sqlite3-wal",root/"knowledge.sqlite3-shm")):
        raise ValueError("Live learning requires local profile files")
    ledger=LearningLedger(profile,game,caps,variant=variant,workflow=workflow)
    before=ledger.summary()
    start=time.monotonic()
    deadline=start+seconds
    first_seed=ledger.reserve(episodes,initial_seed=initial_seed)
    batch=uuid.uuid4().hex
    reports=[]
    total=0
    latched=False
    stop="episode budget"

    def cancellation_requested():
        nonlocal latched
        latched=latched or bool(cancelled and cancelled())
        return latched

    def stopping():
        return cancellation_requested() or time.monotonic()>=deadline

    for index in range(episodes):
        if stopping():
            stop="cancelled" if latched else "deadline"
            break
        if total>=actions:
            stop="action budget"
            break
        if deadline-time.monotonic()<.1:
            stop="deadline"
            break
        if not batch_boundary(admission,episodes-index,stopping,
                completed_sessions=[row['session'] for row in reports],actions=total):
            stop="cancelled" if latched else "deadline"
            break
        seed=first_seed+index
        policy=ledger.learner()
        metadata=context(environment=game,workflow=workflow,mode="learn",network_authorized=False)
        metadata.update(batch_id=batch,episode=index+1,seed=seed,learning_authorized=True,learning_variant=variant)
        recording=Recording(root,terminal_reserve=8192)
        env=None
        handed_off=False
        try:
            recording.event("session_context",**metadata)
            env=factory()
            if type(env) is not factory or capabilities_for(env)!=caps:
                raise ValueError("Live learning environment capability scope differs")
            env.reset(seed)
            remaining=min(EPISODE_SECONDS,deadline-time.monotonic())
            if stopping() or remaining<.1:
                raise InterruptedError("Offline learning cancelled before scheduler")
            if progress is not None:
                progress(stage="learning-episode",episode=index+1,actions=total,learning=ledger.summary())
            def show(obs,count):
                if preview is not None:
                    preview(obs,total+count)
            handed_off=True
            report=run_hybrid(env,(),lambda obs:None,seconds=remaining,
                max_actions=min(EPISODE_ACTIONS,actions-total),max_requests=0,max_age_ms=500,
                cancelled=stopping,expected_capabilities=caps,recording=recording,preview=show,
                reward_policy=policy)
            report.update(schema_version=metadata["schema_version"],network_authorized=False,http_requests=0,
                          native_delivery_verified=False,game_learning_verified=False)
            recording.event("session_end",steps=report["actions"],**report)
        except BaseException as exc:
            if env is not None and not handed_off:
                try:
                    env.close()
                except Exception:
                    pass
            record_failure(recording,exc,stage="offline_learning",context=metadata)
            if isinstance(exc,InterruptedError):
                return dict(game=game,batch_id=batch,episodes=reports,actions=None,
                            completed_actions=total,stop="interrupted recording",learning_variant=variant,
                            incomplete_session=recording.id,learning_before=before,learning_after=ledger.summary(),
                            recording_complete=False,automatic_promotion=False)
            raise
        total+=report["actions"]
        # The in-memory learner only stages evidence. Never persist an uncertain
        # or cancelled episode, and never retry a failed commit automatically.
        committed=False
        if report["actions"] and not policy.unknown and report["stop"]!="cancelled" and not cancellation_requested():
            try:
                ledger.commit(recording.id,seed,policy,report,cancelled=cancellation_requested)
                committed=True
            except InterruptedError:
                latched=True
            except BaseException as exc:
                # The raw log is complete; an unsuccessful evidence transaction
                # must not relabel it as an incomplete action trajectory.
                exc._cvplay_live_progress=dict(stage="evidence_commit",session=recording.id,
                    recording_complete=True,learning_committed=False,actions=report["actions"])
                raise
        reports.append(dict(seed=seed,session=recording.id,committed=committed,**report))
        if progress is not None:
            progress(stage="learning-episode-complete",episode=index+1,actions=total,learning=ledger.summary())
        if stopping():
            stop="cancelled" if latched else "deadline"
            break
        if total>=actions:
            stop="action budget"
            break
        # Training is explicitly resettable, but only a verified completed
        # terminal or bounded action budget can justify the next episode.
        if not committed or report["stop"] not in ("terminal","action budget"):
            stop="nonterminal or uncertain episode stop"
            break
    return dict(game=game,batch_id=batch,episodes=reports,actions=total,stop=stop,learning_variant=variant,
                learning_before=before,learning_after=ledger.summary(),recording_complete=True,
                automatic_promotion=False,holdout_evaluated=False,network_authorized=False,
                http_requests=0,native_desktop=False,elapsed_seconds=time.monotonic()-start)
