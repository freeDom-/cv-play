"""Neural CI experiments run in fresh interpreters. Keep independent trial roots."""

# These are stdin programs, not imports into the coordinator. Order is the
# original serial CI order, and each train/evaluate sequence stays together.
EXPERIMENTS = (
    ("Fresh adaptive six-genre qualification", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.unified_learning import UnifiedRun
with TemporaryDirectory() as root:
    run = UnifiedRun.create(Path(root) / "unified", episodes=2, steps=24,
                            repetitions=2, neural=True)
    while run.status()["state"] == "created":
        run.advance()
    result = run.advance(holdout=True)
    assert result["total"] == 6 and result["holdout_evaluated"]
    assert not result["promotion"]
    print(json.dumps(result, indent=2))
"""),
    ("Fresh six-genre learning search", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.qualification_v2 import GAMES
from cvplay.learning_search import train,evaluate,summary
with TemporaryDirectory() as root:
    profile=Path(root)/"search"
    trained=train(profile,games=tuple(GAMES),episodes=4,steps=12,neural=True)
    result=evaluate(profile,trained["artifact"])
    assert result["total_games"]==6 and result["holdout_evaluated"]
    assert not result["promotion"]
    print("LEARNING_SEARCH "+json.dumps(summary(result),sort_keys=True))
"""),
    ("Progressive continual learning curves", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.longitudinal import train,evaluate,summary
with TemporaryDirectory() as root:
    profile=Path(root)/"curve"
    trained=train(profile,games=("stages","platformer"),horizons=(8,16,24),
                  episodes=4,updates=4,seed=7)
    result=evaluate(profile,trained["artifact"])
    assert result["holdout_evaluated"] and not result["promotion"]
    print("LONGITUDINAL "+json.dumps(summary(result),sort_keys=True))
"""),
    ("Compute-matched active learning curves", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.active_experiment import train,evaluate,summary
with TemporaryDirectory() as root:
    profile=Path(root)/"curve"
    trained=train(profile,games=("stages","platformer"),horizons=(16,32),
                  episodes=8,updates=4,seed=7)
    result=evaluate(profile,trained["artifact"])
    assert result["holdout_evaluated"] and not result["promotion"]
    print("ACTIVE_LEARNING "+json.dumps(summary(result),sort_keys=True))
"""),
    ("Reserved adapter and visual variation evaluation", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.active_experiment import train
from cvplay.transfer_probe import evaluate,summary
with TemporaryDirectory() as root:
    profile=Path(root)/"source"
    trained=train(profile,games=("stages",),horizons=(8,16),episodes=4,updates=4)
    result=evaluate(profile,trained["artifact"],source="stages",target="platformer",authorize=True)
    assert result["target_training_actions"]==0 and not result["promotion"]
    print("TRANSFER_PROBE "+json.dumps(summary(result),sort_keys=True))
"""),
    ("Matched visual robustness comparison", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.visual_robustness import train,evaluate
with TemporaryDirectory() as root:
    for game in ("stages","platformer"):
        profile=Path(root)/game
        trained=train(profile,game=game,episodes=8,steps=16,updates=32)
        result=evaluate(profile,trained["artifact"],authorize=True)
        assert result["holdout_evaluated"] and not result["promotion"]
        print("VISUAL_ROBUSTNESS "+json.dumps(dict(game=game,metrics=result["metrics"],
            replay_transitions=trained["replay_transitions"],replay_bytes=trained["replay_bytes"],
            results={v:{k:r[k] for k in ("summary","changed_initial_frames","train_overlap",
                "development_overlap","greedy_agreement")} for v,r in result["results"].items()}),sort_keys=True))
"""),
    ("Self-supervised visual representation comparison", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.self_supervised import train,evaluate
with TemporaryDirectory() as root:
    for game in ("stages","platformer"):
        profile=Path(root)/game
        trained=train(profile,game=game,pretrain_episodes=4,episodes=4,steps=16,
                      pretrain_updates=16,updates=16)
        report=evaluate(profile,trained["artifact"],authorize=True)
        assert report["holdout_evaluated"] and not report["promotion"]
        print("SELF_SUPERVISED "+json.dumps(dict(game=game,encoder=report["encoder"],
            pretraining_transitions=report["pretraining_transitions"],
            replay_transitions=report["replay_transitions"],
            stages=[dict(step=s["step"],metrics=s["metrics"],
                development=s["development"]["summary"],holdout=s["holdout"]["summary"],
                overlaps={k:v for k,v in s.items() if k.endswith("_overlap")})
                for s in report["stages"]]),sort_keys=True))
"""),
    ("Advanced DQN incremental ablations", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.advanced_dqn import train,evaluate
with TemporaryDirectory() as root:
    for game in ("stages","platformer"):
        profile=Path(root)/game
        trained=train(profile,game=game,episodes=4,steps=16,updates=16)
        report=evaluate(profile,trained["artifact"],authorize=True)
        assert report["holdout_evaluated"] and not report["promotion"]
        print("ADVANCED_DQN "+json.dumps(dict(game=game,metrics=report["metrics"],
            replay_transitions=report["replay_transitions"],replay_bytes=report["replay_bytes"],
            development=report["development"]["summary"],holdout=report["holdout"]["summary"],
            train_overlap=report["train_holdout_overlap"],
            dev_overlap=report["development_holdout_overlap"]),sort_keys=True))
"""),
    ("Extended research multi-seed smoke experiment", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.research_run import ResearchRun
with TemporaryDirectory() as root:
    run=ResearchRun.create(Path(root)/"research",game="stages",algorithm="double",
        checkpoints=[8,16],steps=16,updates=2,repetitions=2,evaluation_episodes=4,seed=7)
    while run.overview()["state"]=="created":
        run.advance()
    result=run.advance(holdout=True)
    assert result["holdout_evaluated"] and not result["promotion"]
    print("EXTENDED_RESEARCH "+json.dumps(dict(spec=result["spec"],seconds=result["seconds"],
        aggregate=result["aggregate"],training=[dict(repetition=r["repetition"],
          stages=[{k:v for k,v in s.items() if k!="development"} |
                  {"development":s["development"]["summary"]} for s in r["stages"]])
          for r in result["training"]],
        holdout=[dict(repetition=r["repetition"],stages=[dict(episode=s["episode"],
            holdout=s["holdout"]["summary"],train_overlap=s["train_overlap"],
            development_overlap=s["development_overlap"]) for s in r["stages"]])
            for r in result["holdout"]]),sort_keys=True))
"""),
    ("Matched multi-seed dueling validation", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.dueling_validation import train,evaluate,summary
with TemporaryDirectory() as root:
    profile=Path(root)/"dueling"
    trained=train(profile,games=("stages","platformer"),episodes=8,steps=16,updates=32,seeds=(7,8,9))
    result=evaluate(profile,trained["artifact"],authorize=True)
    assert result["holdout_evaluated"] and not result["promotion"]
    print("DUELING_VALIDATION "+json.dumps(summary(result),sort_keys=True))
"""),
    ("Multi-seed palette representation and augmentation", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.palette_learning import train,evaluate,summary
with TemporaryDirectory() as root:
    profile=Path(root)/"palette"
    trained=train(profile,game="stages",episodes=8,steps=16,updates=32,seeds=(7,8,9))
    result=evaluate(profile,trained["artifact"],authorize=True)
    assert result["holdout_evaluated"] and not result["promotion"]
    print("PALETTE_LEARNING "+json.dumps(summary(result),sort_keys=True))
"""),
    ("Strategic frontier exploration and native credit", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.strategic_learning import train,evaluate,summary
with TemporaryDirectory() as root:
    for game in ("gates","workshop"):
        profile=Path(root)/game
        trained=train(profile,game=game,episodes=8,steps=24,updates=2,seed=7)
        result=evaluate(profile,trained["artifact"],authorize=True)
        assert result["holdout_evaluated"] and not result["promotion"]
        print("STRATEGIC_LEARNING "+json.dumps(summary(result),sort_keys=True))
"""),
    ("Extended public reference evaluation", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.extended_reference import train,evaluate,summary
with TemporaryDirectory() as root:
    profile=Path(root)/"reference"
    trained=train(profile,episodes=8,steps=16,repetitions=2,evaluation_episodes=4)
    result=evaluate(profile,trained["artifact"],authorize=True)
    assert result["total_games"]==6 and not result["promotion"]
    print("EXTENDED_REFERENCE "+json.dumps(summary(result),sort_keys=True))
"""),
    ("Foreground-relative visual representation", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.relative_learning import train,evaluate,summary
with TemporaryDirectory() as root:
    for game in ("stages","platformer"):
        profile=Path(root)/game
        trained=train(profile,game=game,episodes=4,steps=16,updates=16,seeds=(7,8))
        report=evaluate(profile,trained["artifact"],authorize=True)
        assert report["holdout_evaluated"] and not report["promotion"]
        print("RELATIVE_LEARNING "+json.dumps(summary(report),sort_keys=True))
"""),
    ("Balanced multi-source visual encoder", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.multisource_encoder import train,rebuild,summary
with TemporaryDirectory() as root:
    profile=Path(root)/"multisource"
    report=train(profile,episodes=4,steps=16,updates=16)
    stored,_=rebuild(profile,report["artifact"])
    assert not stored["target_accessed"] and not stored["promotion"]
    print("MULTISOURCE_ENCODER "+json.dumps(summary(report),sort_keys=True))
"""),
    ("Few-shot target adaptation", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.multisource_encoder import train as pretrain
from cvplay.few_shot_adaptation import train,evaluate,summary
with TemporaryDirectory() as root:
    source=Path(root)/"bank"
    target=Path(root)/"adaptation"
    bank=pretrain(source,episodes=4,steps=16,updates=16)
    run=train(target,source,bank["artifact"],episodes=4,steps=16,updates=16)
    report=evaluate(target,run["artifact"],source,authorize=True)
    assert report["holdout_evaluated"] and not report["promotion"]
    print("FEW_SHOT_ADAPTATION "+json.dumps(summary(report),sort_keys=True))
"""),
    ("Independent multi-seed transfer validation", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.transfer_validation import train,evaluate,summary
with TemporaryDirectory() as root:
    path=Path(root)/"transfer"
    run=train(path,games=["platformer","workshop"],episodes=4,
              steps=8,updates=4,repetitions=2)
    report=evaluate(path,run["artifact"],authorize=True)
    assert report["holdout_evaluated"] and not report["promotion"]
    print("TRANSFER_VALIDATION "+json.dumps(summary(report),sort_keys=True))
"""),
    ("Success-aware native trajectory replay", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.success_replay import train,evaluate,summary
with TemporaryDirectory() as root:
    for game in ("stages","platformer"):
        path=Path(root)/game
        run=train(path,game=game,episodes=8,steps=24,updates=16,seed=7)
        report=evaluate(path,run["artifact"],authorize=True)
        assert report["holdout_evaluated"] and not report["promotion"]
        print("SUCCESS_REPLAY "+json.dumps(summary(report),sort_keys=True))
"""),
    ("Causal frame and action history", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.causal_context import train,evaluate,summary
with TemporaryDirectory() as root:
    for game in ("stages","platformer"):
        path=Path(root)/game
        run=train(path,game=game,episodes=4,steps=16,updates=8,seed=7)
        report=evaluate(path,run["artifact"],authorize=True)
        assert report["holdout_evaluated"] and not report["promotion"]
        print("CAUSAL_CONTEXT "+json.dumps(summary(report),sort_keys=True))
"""),
    ("Longer-budget adaptive native exploration", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.adaptive_exploration import train,evaluate,summary
with TemporaryDirectory() as root:
    for game in ("platformer","workshop"):
        path=Path(root)/game
        run=train(path,game=game,episodes=16,steps=24,updates=2,seed=7)
        report=evaluate(path,run["artifact"],authorize=True)
        assert report["holdout_evaluated"] and not report["promotion"]
        print("ADAPTIVE_EXPLORATION "+json.dumps(summary(report),sort_keys=True))
"""),
    ("Independent longer-budget learning validation", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.learning_validation import train,evaluate,summary
with TemporaryDirectory() as root:
    path=Path(root)/"learning"
    run=train(path,games=["platformer","workshop"],episodes=16,
              steps=24,updates=2,repetitions=2)
    report=evaluate(path,run["artifact"],authorize=True)
    assert report["holdout_evaluated"] and not report["promotion"]
    print("LEARNING_VALIDATION "+json.dumps(summary(report),sort_keys=True))
"""),
    ("Native success conversion", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.success_conversion import train,evaluate,summary
with TemporaryDirectory() as root:
    for game in ("stages","platformer"):
        path=Path(root)/game
        run=train(path,game=game,episodes=8,steps=16,updates=8,seed=7)
        report=evaluate(path,run["artifact"],authorize=True)
        assert report["holdout_evaluated"] and not report["promotion"]
        print("SUCCESS_CONVERSION "+json.dumps(summary(report),sort_keys=True))
"""),
    ("Independent causal-context replication", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.causal_replication import train,evaluate,summary
with TemporaryDirectory() as root:
    for game in ("stages","platformer"):
        path=Path(root)/game
        run=train(path,game=game,episodes=4,steps=16,updates=8,repetitions=2)
        report=evaluate(path,run["artifact"],authorize=True)
        assert report["holdout_evaluated"] and not report["promotion"]
        print("CAUSAL_REPLICATION "+json.dumps(summary(report),sort_keys=True))
"""),
    ("Combined successful imitation and native reinforcement", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.hybrid_conversion import train,evaluate,summary
with TemporaryDirectory() as root:
    for game in ("stages","platformer"):
        path=Path(root)/game
        run=train(path,game=game,episodes=8,steps=16,updates=8,seed=7)
        report=evaluate(path,run["artifact"],authorize=True)
        assert report["holdout_evaluated"] and not report["promotion"]
        print("HYBRID_CONVERSION "+json.dumps(summary(report),sort_keys=True))
"""),
    ("Independent success-conversion validation", r"""import json
from pathlib import Path
from tempfile import TemporaryDirectory
from cvplay.conversion_validation import train,evaluate,summary
with TemporaryDirectory() as root:
    path=Path(root)/"conversion"
    run=train(path,games=["stages","platformer"],episodes=8,
              steps=16,updates=8,repetitions=2)
    report=evaluate(path,run["artifact"],authorize=True)
    assert report["holdout_evaluated"] and not report["promotion"]
    print("CONVERSION_VALIDATION "+json.dumps(summary(report),sort_keys=True))
"""),
)
