"""Frozen, paired offline Live Play evaluation on a disjoint seed range."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
import math
import time

from .actions import capabilities_for,action_dict
from .hybrid import run_hybrid
from .live_learning import LearningLedger,RegionLearner,_offline_learning_environments
from .live_diagnostics import context,record_failure
from .replay import _read,_frame,_action,MAX_LOG_BYTES
from .storage import Recording,canonical
from .live_storage_admission import batch_boundary
from .visual_exploration import VisualExplorer

HOLDOUT_SEEDS=tuple(range(700000000,700000008))
MIXED_HOLDOUT_SEEDS=tuple(range(720000000,720000008))
MAX_STEPS=32
EPISODE_SECONDS=10


def _metrics(rows):
    by_kind=defaultdict(Counter)
    count=0
    positive=0
    reward=0.
    terminal=0
    for row in rows:
        terminal+=int(row["terminal"])
        for action in row["trace"]:
            count+=1
            r=action["reward"]
            positive+=int(r>0)
            reward+=r
            bucket=by_kind[action["kind"]]
            bucket["actions"]+=1
            bucket["positive"]+=int(r>0)
            bucket["reward"]+=r
    return dict(episodes=len(rows),completed_terminals=terminal,
                terminal_rate=terminal/len(rows) if rows else None,
                actions=count,positive=positive,nonpositive=count-positive,
                positive_rate=positive/count if count else None,
                mean_reward=reward/count if count else None,
                total_reward=reward,zero_action_episodes=sum(not row["trace"] for row in rows),
                by_kind={k:dict(actions=v["actions"],positive=v["positive"],nonpositive=v["actions"]-v["positive"],
                                total_reward=v["reward"],mean_reward=v["reward"]/v["actions"],
                                positive_rate=v["positive"]/v["actions"]) for k,v in sorted(by_kind.items())})


def _trace(recording,report,caps):
    path=recording.path
    events=[json.loads(line) for line in _read(path/"events.jsonl",MAX_LOG_BYTES).splitlines()]
    initial=[e for e in events if e.get("event")=="initial_observation"]
    pairs=[e for e in events if e.get("event") in ("action_request","action_result")]
    if (len(initial)!=1 or events[-1].get("event")!="session_end" or
            events[-1].get("steps")!=report["actions"] or events[-1].get("stop")!=report["stop"] or
            events[-1].get("reward")!=report["reward"] or events[-1].get("terminal") is not report["terminal"] or
            events[-1].get("learning")!=report.get("learning") or
            len(pairs)!=report["actions"]*2 or any(e.get("event") in ("session_error","action_skipped") for e in events)):
        raise ValueError("Incomplete holdout trajectory")
    first=initial[0]["frame"][:-4]
    _frame(path,initial[0]["frame"],first)
    previous=first
    trace=[]
    for i in range(report["actions"]):
        req,res=pairs[i*2:i*2+2]
        before,after=req["before"][:-4],res["after"][:-4]
        reward=res.get("reward")
        if (req.get("event")!="action_request" or res.get("event")!="action_result"
                or req.get("step")!=i or res.get("step")!=i or before!=previous
                or res.get("reward_source")!="native" or type(reward) not in (int,float)
                or not math.isfinite(reward) or type(res.get("terminal")) is not bool
                or (res["terminal"] and i!=report["actions"]-1)):
            raise ValueError("Invalid holdout transition")
        action=_action(req["key"],caps)
        if req.get("action")!=action_dict(action):
            raise ValueError("Holdout action differs from recorded key")
        _frame(path,req["before"],before)
        _frame(path,res["after"],after)
        trace.append(dict(step=i,before=before,after=after,key=action.key,
                          kind=getattr(action,"kind","tap"),reward=reward,terminal=res["terminal"]))
        previous=after
    if ((sum(r["reward"] for r in trace) if trace else None)!=report["reward"]
            or bool(trace and trace[-1]["terminal"]) is not report["terminal"]):
        raise ValueError("Holdout summary differs from recorded outcomes")
    return dict(session=recording.id,initial_frame=first,trace=trace,terminal=report["terminal"],
                stop=report["stop"],reward=sum(r["reward"] for r in trace),http_requests=0,
                **({"learning":report["learning"]} if "learning" in report else {}))


def evaluate(profile,game,*,authorize=False,episodes=8,steps=32,cancelled=None,
             progress=None,workflow="cli",admission=None,holdout_seeds=None,variant="relative-v1"):
    if authorize is not True:
        raise ValueError("Explicit frozen holdout authorization required")
    if type(episodes) is not int or not 1<=episodes<=len(HOLDOUT_SEEDS) or type(steps) is not int or not 1<=steps<=MAX_STEPS:
        raise ValueError("Invalid live holdout budget")
    from .live_learning import policy_name
    policy_name(variant)
    if holdout_seeds is None:
        holdout_seeds=(HOLDOUT_SEEDS if variant=="relative-v1" else MIXED_HOLDOUT_SEEDS)[:episodes]
    elif (type(holdout_seeds) is not tuple or len(holdout_seeds)!=episodes or
            any(type(seed) is not int or not ((710000000 if variant=="relative-v1" else 720000000)<=seed<(720000000 if variant=="relative-v1" else 730000000)
                or 730000000<=seed<740000000) for seed in holdout_seeds) or
            len(set(holdout_seeds))!=episodes):
        raise ValueError("Invalid independent holdout seeds")
    if any(fn is not None and not callable(fn) for fn in (cancelled,progress,admission)):
        raise ValueError("Invalid holdout callbacks")
    factory=_offline_learning_environments(variant,workflow=workflow).get(game)
    if factory is None:
        raise ValueError("Live learning requires a registered offline pointer game")
    caps=capabilities_for(factory)
    ledger=LearningLedger(profile,game,caps,read_only=True,variant=variant,workflow=workflow)
    rows,before=ledger.snapshot()
    if not rows:
        raise ValueError("No committed live learning evidence")
    snapshot=sha256(canonical(rows).encode()).hexdigest()
    train_initial,train_frames=ledger.training_frames()
    latched=False
    def stopping():
        nonlocal latched
        latched=latched or bool(cancelled and cancelled())
        return latched
    arms={"exploration":[],"frozen":[]}
    start=time.monotonic()
    for i,seed in enumerate(holdout_seeds):
        pair={}
        for arm in arms:
            completed=[row for results in arms.values() for row in results]+list(pair.values())
            if not batch_boundary(admission,2*(episodes-i)-len(pair),stopping,
                    completed_sessions=[row["session"] for row in completed],
                    actions=sum(len(row["trace"]) for row in completed),completed_pairs=len(arms["frozen"])):
                break
            recording=Recording(profile.root,terminal_reserve=8192)
            metadata=context(environment=game,workflow=workflow,mode="evaluate",network_authorized=False)
            metadata.update(seed=seed,split="holdout",arm=arm,learning_authorized=False,
                            learning_snapshot=snapshot,learning_variant=variant)
            env=None
            handed_off=False
            try:
                recording.event("session_context",**metadata)
                env=factory()
                if type(env) is not factory or capabilities_for(env)!=caps:
                    raise ValueError("Holdout environment capability scope differs")
                env.reset(seed)
                if progress is not None:
                    progress(stage="learning-holdout",episode=i+1,arm=arm,actions=0)
                options={"local_policy":VisualExplorer(caps)} if arm=="exploration" else {
                    "reward_policy":RegionLearner(caps,rows,frozen=True,variant=variant)}
                handed_off=True
                report=run_hybrid(env,(),lambda obs:None,seconds=EPISODE_SECONDS,
                    max_actions=steps,max_requests=0,max_age_ms=1000,cancelled=stopping,
                    expected_capabilities=caps,recording=recording,**options)
                recording.event("session_end",steps=report["actions"],**report)
                if stopping() or report["stop"]=="cancelled":
                    break
                pair[arm]=dict(seed=seed,**_trace(recording,report,caps))
            except BaseException as exc:
                if env is not None and not handed_off:
                    try:
                        env.close()
                    except Exception:
                        pass
                record_failure(recording,exc,stage="offline_holdout",context=metadata)
                if isinstance(exc,InterruptedError) and stopping():
                    break
                raise
        if len(pair)!=2:
            break
        if pair["exploration"]["initial_frame"]!=pair["frozen"]["initial_frame"]:
            raise ValueError("Holdout pair has different initial frames")
        for arm in arms:
            arms[arm].append(pair[arm])
    stopping()
    if ledger.snapshot()!=(rows,before) or ledger.training_frames()!=(train_initial,train_frames):
        raise RuntimeError("Learning evidence changed during frozen evaluation")
    metrics={arm:_metrics(results) for arm,results in arms.items()}
    unseen={arm:_metrics([dict(row,trace=[t for t in row["trace"] if t["before"] not in train_frames])
                          for row in results]) for arm,results in arms.items()}
    # The filtered metric is action-level; terminal coverage belongs to the
    # full trajectories, not the subset of previously unseen frame hashes.
    for value in unseen.values():
        for field in ("episodes","completed_terminals","terminal_rate","zero_action_episodes"):
            value.pop(field,None)
    overlap={arm:dict(initial_frames=sum(row["initial_frame"] in train_initial for row in results),
                      action_frames=sum(t["before"] in train_frames for row in results for t in row["trace"]))
             for arm,results in arms.items()}
    learned=metrics["frozen"]
    complete=len(arms["frozen"])==episodes and not latched
    # Provisional acceptance thresholds apply to MovingPuzzle, not arbitrary
    # reward scales, and require both action families plus terminal coverage.
    moving_pass=None
    if game=="moving" and complete:
        kinds=learned["by_kind"]
        moving_pass=bool(learned["terminal_rate"]>=.9 and learned["positive_rate"] is not None
            and learned["positive_rate"]>=.9 and learned["mean_reward"]>=.8
            and kinds.get("click",{}).get("positive_rate",0)>=.95
            and kinds.get("drag",{}).get("positive_rate",0)>=.9
            and unseen["frozen"]["by_kind"].get("click",{}).get("positive_rate",0)>=.95
            and unseen["frozen"]["by_kind"].get("drag",{}).get("positive_rate",0)>=.9)
    return dict(schema_version=1,game=game,learning_snapshot=snapshot,training=before,learning_variant=variant,
                requested_pairs=episodes,completed_pairs=len(arms["frozen"]),holdout_seeds=list(holdout_seeds),
                holdout_evaluated=complete,cancelled=latched,metrics=metrics,results=arms,
                training_frame_overlap=overlap,unseen_action_metrics=unseen,
                paired_reward_deltas=[b["reward"]-a["reward"] for a,b in zip(arms["exploration"],arms["frozen"])],
                moving_acceptance_passed=moving_pass,learning_mutated=False,automatic_promotion=False,
                native_desktop=False,network_authorized=False,http_requests=0,elapsed_seconds=time.monotonic()-start)
