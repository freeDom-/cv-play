"""Independent public-seed Live Play learning replication.

All profiles are fresh, all training finishes before holdout, and no policy is
selected or tuned using evaluation. Negative and missing evidence is reported.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

from .actions import capabilities_for
from .knowledge_library import environments
from .live_learning import LearningLedger
from .live_learning_run import run
from .live_learning_evaluation import evaluate
from .storage import Profile, canonical

GAMES=("moving","anchors","markers")
REPETITIONS=2
TRAIN_EPISODES=6
TRAIN_ACTIONS=96
TRAIN_SECONDS=30
HOLDOUT_PAIRS=4
HOLDOUT_STEPS=24


def plan():
    return tuple(dict(game=game,repetition=rep,
        train_seeds=tuple(range(310100000+10000*g+100*rep,
                                310100000+10000*g+100*rep+TRAIN_EPISODES)),
        holdout_seeds=tuple(range(710100000+10000*g+100*rep,
                                  710100000+10000*g+100*rep+HOLDOUT_PAIRS)))
        for g,game in enumerate(GAMES) for rep in range(REPETITIONS))


def replicate(root,*,authorize_learning=False,authorize_evaluation=False):
    if authorize_learning is not True or authorize_evaluation is not True:
        raise ValueError("Explicit independent learning and evaluation authorization required")
    root=Path(root)
    if root.exists() or root.is_symlink():
        raise ValueError("Independent replication requires a new workspace")
    root.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    frozen=[]
    for spec in plan():
        game=spec["game"]
        profile=Profile(root/(game+"-"+str(spec["repetition"])))
        caps=capabilities_for(environments()[game])
        result=run(profile,game,authorize=True,authorize_learning=True,
                   seconds=TRAIN_SECONDS,episodes=TRAIN_EPISODES,actions=TRAIN_ACTIONS,
                   initial_seed=spec["train_seeds"][0])
        ledger=LearningLedger(profile,game,caps,read_only=True)
        snapshot=ledger.snapshot()
        frames=ledger.training_frames()
        if profile.champion()!=(None,[]) or profile.history():
            raise RuntimeError("Independent learning unexpectedly changed reviewed skills")
        summary=dict(game=game,repetition=spec["repetition"],
                     reserved_training_seeds=list(spec["train_seeds"]),
                     holdout_seeds=list(spec["holdout_seeds"]),
                     training=dict(episodes=[dict(seed=e["seed"],actions=e["actions"],committed=e["committed"],
                         reward=e["reward"],terminal=e["terminal"],stop=e["stop"],
                         learning=e["learning"]) for e in result["episodes"]],
                         actions=result["actions"],stop=result["stop"],seconds=result["elapsed_seconds"],
                         ledger=snapshot[1]),
                     learning_snapshot=sha256(canonical(snapshot[0]).encode()).hexdigest())
        frozen.append((summary,profile,ledger,snapshot,frames))
    # Verify all training ledgers before any held-out environment is opened.
    for _,_,ledger,snapshot,frames in frozen:
        if ledger.snapshot()!=snapshot or ledger.training_frames()!=frames:
            raise RuntimeError("Independent training evidence changed before holdout")
    reports=[]
    for summary,profile,ledger,snapshot,frames in frozen:
        if not snapshot[0]:
            summary["evaluation"]=None
            summary["evaluation_status"]="no committed learning evidence"
        else:
            report=evaluate(profile,summary["game"],authorize=True,episodes=HOLDOUT_PAIRS,
                            steps=HOLDOUT_STEPS,holdout_seeds=tuple(summary["holdout_seeds"]))
            if report["learning_snapshot"]!=summary["learning_snapshot"]:
                raise RuntimeError("Independent frozen snapshot differs")
            summary["evaluation"]={k:report[k] for k in (
                "completed_pairs","requested_pairs","holdout_evaluated","metrics","training_frame_overlap",
                "unseen_action_metrics","paired_reward_deltas","moving_acceptance_passed","elapsed_seconds")}
            summary["evaluation"]["frozen_decisions"]=[dict(seed=row["seed"],stop=row["stop"],learning=row["learning"])
                for row in report["results"]["frozen"]]
            summary["evaluation_status"]="complete" if report["holdout_evaluated"] else "incomplete"
        if ledger.snapshot()!=snapshot or ledger.training_frames()!=frames or profile.champion()!=(None,[]) or profile.history():
            raise RuntimeError("Independent evaluation mutated learning or reviewed skills")
        reports.append(summary)
    return dict(schema_version=1,games=list(GAMES),repetitions=REPETITIONS,
                budget=dict(training_episodes=TRAIN_EPISODES,training_actions=TRAIN_ACTIONS,
                            training_seconds=TRAIN_SECONDS,holdout_pairs=HOLDOUT_PAIRS,holdout_steps=HOLDOUT_STEPS),
                results=reports,completed_evaluations=sum(r["evaluation_status"]=="complete" for r in reports),
                all_training_frozen_before_holdout=True,learning_mutated=False,automatic_promotion=False,
                native_desktop=False,network_authorized=False,cross_game_reward_aggregation=False,
                elapsed_seconds=time.monotonic()-started)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",required=True,type=Path)
    parser.add_argument("--authorize-learning",action="store_true")
    parser.add_argument("--authorize-evaluation",action="store_true")
    args=parser.parse_args()
    result=replicate(args.workspace,authorize_learning=args.authorize_learning,
                     authorize_evaluation=args.authorize_evaluation)
    print(json.dumps(result,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
