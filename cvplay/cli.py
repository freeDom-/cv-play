"""Local command-line application."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

from .demo import DemoGame
from .algorithms import create_algorithm, exploration_algorithm
from .anchor_game import AnchorPuzzle
from .moving import MovingPuzzle
from .tictactoe import TicTacToe
from .markers import MarkerPuzzle
from .puzzle import GatePuzzle
from .experiments import Experiment, ExperimentStore
from .engine import run_episode, train_iteration
from .storage import Profile
from .model_config import register_model, configured_model
from .models import ModelRequestError


def main(argv=None):
    try:
        return _main(argv)
    except ModelRequestError as exc:
        raise SystemExit(str(exc)) from None


def _main(argv=None):
    games = {"stages": (DemoGame, "Complete three stages"), "gates": (GatePuzzle, "Open four gates")}
    from .targets import TargetPuzzle
    games["targets"] = (TargetPuzzle, "Complete three extended-action targets")
    games["markers"] = (MarkerPuzzle, "Complete three off-grid marker objectives")
    games["anchors"] = (AnchorPuzzle, "Locate and click the target")
    games["moving"] = (MovingPuzzle, "Complete two relocated visual objectives")
    games["tictactoe"] = (TicTacToe, "Learn the board game and achieve positive native outcomes")
    from .benchmark_games import TimingPlatformer, ResourceWorkshop
    games["platformer"] = (TimingPlatformer, "Reach the flag")
    games["workshop"] = (ResourceWorkshop, "Complete the visible objective")
    game_choices = tuple(games)
    extended_games = tuple(name for name, (factory, _) in games.items()
                           if getattr(factory, "action_capabilities", None) is not None
                           and factory.action_capabilities.extended)
    parser = argparse.ArgumentParser(prog="cv-play")
    parser.add_argument("--profile", type=Path, default=Path(".cv-play/demo"))
    sub = parser.add_subparsers(dest="command", required=True)
    from .resources import worker_arg
    resource=sub.add_parser("resource-plan",help="Inspect conservative CPU/GPU resource admission")
    resource.add_argument("--workers",type=worker_arg,default="auto")
    resource.add_argument("--episodes",type=int,default=8)
    resource.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    resource.add_argument("--worker-mib",type=int,default=256)
    resource.add_argument("--memory-budget-mib",type=int)
    resource.add_argument("--gpu-mib",type=int,default=256)
    system=sub.add_parser("system-qualify",help="Measure bounded local API and capture diagnostics")
    system.add_argument("--requests",type=int,default=12)
    system.add_argument("--frames",type=int,default=12)
    qualification=sub.add_parser("qualification-train",help="Train independent public multi-genre fixtures")
    qualification.add_argument("--games",nargs="+",choices=("board","platformer","management","racing","rpg","strategy"),default=None)
    qualification.add_argument("--steps",type=int,default=24)
    sub.add_parser("qualification-discovery-route", help="Qualify a pinned route on a built-in offline fixture only")
    sub.add_parser("qualification-control-memory", help="Measure the visual control-memory preference on a built-in offline fixture")
    sub.add_parser("qualification-learned-catalog", help="Distill visual credit and play an owned offline FrozenLake fixture")
    qualification_eval=sub.add_parser("qualification-evaluate",help="Evaluate frozen multi-genre catalogs")
    qualification_eval.add_argument("id")
    comparison=sub.add_parser("qualification-compare-train",help="Train repeated multi-algorithm public comparisons")
    comparison.add_argument("--games",nargs="+",choices=("board","platformer","management","racing","rpg","strategy"),default=None)
    comparison.add_argument("--algorithms",nargs="+",choices=("finite-v1","adaptive-v1","relative-v1","credit-v1","dqn-v1","actor-critic-v1","novelty-v1","dqn-nstep-v1","relational-v1","relational-transfer-v1","temporal-dqn-v1","temporal-control-v1","ppo-v1","model-based-v1","td-control-v1","dqn-active-v1","dqn-epsilon-control-v1"),default=None)
    comparison.add_argument("--episodes",type=int,default=4)
    comparison.add_argument("--steps",type=int,default=24)
    comparison.add_argument("--repetitions",type=int,default=3)
    comparison_eval=sub.add_parser("qualification-compare-evaluate",help="Reproduce and evaluate selected comparison policies")
    comparison_eval.add_argument("id")
    unified=sub.add_parser("qualification-unified-create",help="Create durable adaptive public qualification")
    unified.add_argument("--games",nargs="+",choices=("board","platformer","management","racing","rpg","strategy"),default=None)
    unified.add_argument("--episodes",type=int,default=2)
    unified.add_argument("--steps",type=int,default=24)
    unified.add_argument("--repetitions",type=int,default=2)
    unified.add_argument("--neural",action="store_true")
    advance=sub.add_parser("qualification-unified-advance",help="Run the next game or explicitly authorized holdout")
    advance.add_argument("--holdout",action="store_true")
    status=sub.add_parser("qualification-unified-status",help="Read durable qualification progress")
    status.add_argument("--game",choices=("board","platformer","management","racing","rpg","strategy"))
    storage=sub.add_parser("workspace-storage",help="Offline workspace usage, backup, verification and restore")
    storage.add_argument("operation",choices=("usage","backup","verify","restore","retention","frame-dedup-plan","frame-dedup","frame-dedup-recover","recording-retention-plan"))
    storage.add_argument("--workspace",type=Path,default=Path(".cv-play-app"))
    storage.add_argument("--backup",type=Path)
    storage.add_argument("--keep",type=int,default=3)
    storage.add_argument("--confirm-plan",help="Exact frame deduplication plan token")
    storage.add_argument("--older-than-days",type=int,default=30)
    storage.add_argument("--route-pins", nargs=4,
                         metavar=("PROFILE_ID", "CANDIDATE", "SHA256", "SCOPE_SHA256"),
                         help="Show exact indexed pins of one explicit candidate in recording-retention-plan")
    app=sub.add_parser("serve",help="Start local-only application service")
    app.add_argument("--port",type=int,default=8765)
    app.add_argument("--workspace",type=Path,default=Path(".cv-play-app"))
    app.add_argument("--enable-native",action="store_true",help="Allow explicitly authorized supervised native desktop sessions")
    app.add_argument("--live-recording-quota-mib",type=int,default=0,help="Per-profile logical Live Play recording admission cap (0 disables)")
    app.add_argument("--live-min-free-mib",type=int,default=256,help="Free-space reserve beyond worst-case recording budget")
    strategy=sub.add_parser("strategy-train",help="Development-only curriculum and strategy selection")
    strategy.add_argument("--library",type=Path)
    strategy_eval=sub.add_parser("strategy-evaluate",help="Evaluate frozen selected strategy on holdout")
    strategy_eval.add_argument("id")
    skill_refine=sub.add_parser("skill-refine-train",help="Bounded autonomous declarative skill refinement")
    skill_refine.add_argument("--rounds",type=int,default=2)
    skill_refine.add_argument("--steps",type=int,default=12)
    skill_refine.add_argument("--endpoint")
    skill_refine.add_argument("--model")
    skill_refine.add_argument("--authorize-model",action="store_true")
    skill_eval=sub.add_parser("skill-refine-evaluate",help="Frozen skill refinement holdout evaluation")
    skill_eval.add_argument("id")
    iterative = sub.add_parser("iterative-train",help="Bounded shared DQN learner with isolated rollout workers")
    iterative.add_argument("--rounds",type=int,default=2)
    iterative.add_argument("--episodes",type=int,default=8)
    iterative.add_argument("--updates",type=int,default=16)
    iterative.add_argument("--workers",type=worker_arg,default=2)
    iterative.add_argument("--seed",type=int,default=0)
    learning = sub.add_parser("learning-create", help="Create a dedicated offline learning run")
    learning.add_argument("--algorithm", choices=("relative","dqn","actor-critic"), required=True)
    learning.add_argument("--episodes", type=int, required=True)
    learning.add_argument("--seed", type=int, default=0)
    learning.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    advance = sub.add_parser("learning-advance", help="Run the next bounded learning phase")
    advance.add_argument("--holdout", action="store_true")
    sub.add_parser("learning-status", help="Inspect a durable learning run")
    learn_live=sub.add_parser("learn-live-offline",help="Explicit persistent visual reward learning on registered pointer fixtures")
    learn_live.add_argument("--game",required=True)
    learn_live.add_argument("--variant",choices=("relative-v1","mixed-v2"),default="relative-v1")
    learn_live.add_argument("--authorize",action="store_true",required=True)
    learn_live.add_argument("--authorize-learning",action="store_true",required=True)
    learn_live.add_argument("--seconds",type=int,default=60)
    learn_live.add_argument("--episodes",type=int,default=4)
    learn_live.add_argument("--max-actions",type=int,default=64)
    learn_live.add_argument("--moving-domain", choices=("moving-appearance-v1",))
    learn_live.add_argument("--moving-appearance", choices=("stock", "sand"))
    evaluate_live=sub.add_parser("evaluate-live-offline",help="Paired frozen holdout evaluation of committed relative learning")
    evaluate_live.add_argument("--game",required=True)
    evaluate_live.add_argument("--variant",choices=("relative-v1","mixed-v2"),default="relative-v1")
    evaluate_live.add_argument("--authorize",action="store_true",required=True)
    evaluate_live.add_argument("--episodes",type=int,default=8)
    evaluate_live.add_argument("--steps",type=int,default=32)
    frozen_export = sub.add_parser(
        "freeze-moving-offline", help="Export a quiescent mixed-v2 MovingPuzzle ledger",
        description="Stop all other processes using the profile before exporting; concurrent writers are unsupported.",
    )
    frozen_export.add_argument("--output", type=Path, required=True)
    frozen_export.add_argument("--moving-domain", choices=("moving-appearance-v1",))
    frozen_play = sub.add_parser("play-moving-frozen-offline", help="Explicit pinned frozen Play of the owned MovingPuzzle simulator")
    frozen_play.add_argument("--snapshot", type=Path, required=True)
    frozen_play.add_argument("--expected-sha256", required=True)
    frozen_play.add_argument("--seed", type=int, default=720000000)
    frozen_play.add_argument("--authorize", action="store_true", required=True)
    frozen_play.add_argument("--moving-domain", choices=("moving-appearance-v1",))
    frozen_play.add_argument("--moving-appearance", choices=("stock", "sand"))
    moving_compare = sub.add_parser("compare-moving-frozen-offline", help="Compare two scoped pinned Moving snapshots")
    for arm in ("incumbent", "challenger"):
        moving_compare.add_argument(f"--{arm}", type=Path, required=True)
        moving_compare.add_argument(f"--{arm}-sha256", required=True)
    moving_compare.add_argument("--moving-domain", choices=("moving-appearance-v1",), required=True)
    moving_compare.add_argument("--authorize", action="store_true", required=True)
    explore_live = sub.add_parser("visual-explore-live",help="Explicitly authorized key-only visual exploration on supported native desktops")
    explore_live.add_argument("--hwnd","--target",dest="hwnd",type=int,required=True)
    explore_live.add_argument("--backend",choices=("windows","linux-x11"),default="windows")
    explore_live.add_argument("--keys",required=True)
    explore_live.add_argument("--allow-holds",action="store_true",help="Explicitly authorize bounded 125/250/500 ms holds")
    explore_live.add_argument("--stagnation-limit",type=int,default=4,help="Maximum consecutive visually unchanged authorized holds after scoped taps")
    explore_live.add_argument("--settle-ms",type=int,default=150)
    explore_live.add_argument("--capture-region",help="Optional client-relative x1,y1,x2,y2 (0..1)")
    explore_live.add_argument("--remember-controls",action="store_true",help="Explicitly reuse and persist native tap-change observations, not rewards or skills")
    explore_live.add_argument("--record-host-call-timing",action="store_true",
                              help="Record bounded host observe/dispatch call brackets, not game or OS event times")
    explore_live.add_argument("--authorize",action="store_true",required=True)
    explore_live.add_argument("--seconds",type=int,default=10)
    explore_live.add_argument("--max-actions",type=int,default=12)
    hybrid_live = sub.add_parser("hybrid-live", help="Supervised native hybrid gameplay (experimental)")
    hybrid_live.add_argument("--hwnd","--target",dest="hwnd",type=int,required=True)
    hybrid_live.add_argument("--backend",choices=("windows","linux-x11"),default="windows")
    hybrid_live.add_argument("--capture-region",help="Optional client-relative x1,y1,x2,y2 (0..1), model-only without a catalog/objective")
    hybrid_live.add_argument("--keys", default="", help="Optional comma-separated authorized keys")
    hybrid_live.add_argument("--actions", default="")
    hybrid_live.add_argument("--buttons", default="")
    hybrid_live.add_argument("--goal", required=True)
    hybrid_live.add_argument("--skills", type=Path)
    hybrid_live.add_argument("--objective", type=Path)
    hybrid_live.add_argument("--endpoint")
    hybrid_live.add_argument("--model")
    hybrid_live.add_argument("--authorize", action="store_true", required=True)
    hybrid_live.add_argument("--authorize-model", action="store_true")
    hybrid_live.add_argument("--seconds", type=float, default=10)
    hybrid_live.add_argument("--interval-ms", type=int, default=50)
    hybrid_live.add_argument("--max-age-ms", type=int, default=500)
    hybrid_live.add_argument("--max-actions", type=int, default=20)
    hybrid_live.add_argument("--max-requests", type=int, default=10)
    hybrid_live.add_argument("--watchdog-ms", type=int, default=3000)
    watchdog = sub.add_parser("watchdog-demo", help="Test independent cooperative stop watchdog")
    watchdog.add_argument("--timeout-ms", type=int, default=500)
    capture = sub.add_parser("capture-demo", help="Measure bounded asynchronous offline capture")
    capture.add_argument("--interval-ms", type=int, default=50)
    capture.add_argument("--frames", type=int, default=20)
    capture.add_argument("--seconds", type=float, default=10)
    capture.add_argument("--consumer-ms", type=int, default=0)
    extended=sub.add_parser("extended-reference-train",help="Run larger independent public reference evaluation")
    extended.add_argument("--games",nargs="+",default=["board","platformer","management","racing","rpg","strategy"])
    extended.add_argument("--episodes",type=int,default=8)
    extended.add_argument("--steps",type=int,default=16)
    extended.add_argument("--repetitions",type=int,default=2)
    extended.add_argument("--evaluation-episodes",type=int,default=4)
    extended.add_argument("--memory-mib",type=int)
    extended_eval=sub.add_parser("extended-reference-evaluate",help="Reconstruct all candidates before authorized reference holdout")
    extended_eval.add_argument("id")
    extended_eval.add_argument("--authorize",action="store_true",required=True)
    extended_eval.add_argument("--memory-mib",type=int)
    strategic=sub.add_parser("strategic-learning-train",help="Compare frontier exploration and longer native credit")
    strategic.add_argument("--game",default="gates")
    strategic.add_argument("--episodes",type=int,default=8)
    strategic.add_argument("--steps",type=int,default=24)
    strategic.add_argument("--updates",type=int,default=2)
    strategic.add_argument("--seed",type=int,default=7)
    strategic_eval=sub.add_parser("strategic-learning-evaluate",help="Reconstruct before authorized strategic holdout")
    strategic_eval.add_argument("id")
    strategic_eval.add_argument("--authorize",action="store_true",required=True)
    palette=sub.add_parser("palette-learning-train",help="Train global channel canonicalization and color augmentation controls")
    palette.add_argument("--game",default="stages")
    palette.add_argument("--episodes",type=int,default=8)
    palette.add_argument("--steps",type=int,default=16)
    palette.add_argument("--updates",type=int,default=32)
    palette.add_argument("--seeds",type=int,nargs="+",default=[7,8,9])
    palette_eval=sub.add_parser("palette-learning-evaluate",help="Reconstruct all repetitions before palette holdout")
    palette_eval.add_argument("id")
    palette_eval.add_argument("--authorize",action="store_true",required=True)
    dueling=sub.add_parser("dueling-validation-train",help="Train matched multi-seed plain, Double and dueling DQN")
    dueling.add_argument("--games",nargs="+",default=["stages","platformer"])
    dueling.add_argument("--episodes",type=int,default=8)
    dueling.add_argument("--steps",type=int,default=16)
    dueling.add_argument("--updates",type=int,default=32)
    dueling.add_argument("--seeds",type=int,nargs="+",default=[7,8,9])
    dueling_eval=sub.add_parser("dueling-validation-evaluate",help="Reconstruct all repetitions before authorized holdout")
    dueling_eval.add_argument("id")
    dueling_eval.add_argument("--authorize",action="store_true",required=True)
    research_create=sub.add_parser("research-create",help="Create extended durable CPU research run")
    research_create.add_argument("--game",required=True)
    research_create.add_argument("--algorithm",required=True)
    research_create.add_argument("--checkpoints",nargs="+",type=int,required=True)
    research_create.add_argument("--steps",type=int,default=64)
    research_create.add_argument("--updates",type=int,default=4)
    research_create.add_argument("--repetitions",type=int,default=5)
    research_create.add_argument("--evaluation-episodes",type=int,default=20)
    research_create.add_argument("--seed",type=int,default=7)
    research_advance=sub.add_parser("research-advance",help="Train next repetition or authorize frozen holdout")
    research_advance.add_argument("--holdout",action="store_true")
    research_advance.add_argument("--all",action="store_true")
    research_advance.add_argument("--memory-mib",type=int)
    sub.add_parser("research-status",help="Export full research report as JSON")
    sub.add_parser("research-recover",help="Recover interrupted research training")
    active_create=sub.add_parser("active-run-create",help="Create a durable per-game active training run")
    active_create.add_argument("--games",nargs="+",required=True)
    active_create.add_argument("--horizons",type=int,nargs="+",default=[16,32,64])
    active_create.add_argument("--episodes",type=int,default=8)
    active_create.add_argument("--updates",type=int,default=8)
    active_create.add_argument("--seed",type=int,default=7)
    active_advance=sub.add_parser("active-run-advance",help="Advance one verified game or authorized holdout")
    active_advance.add_argument("--holdout",action="store_true")
    active_advance.add_argument("--memory-mib",type=int)
    sub.add_parser("active-run-status",help="Inspect durable active run boundaries")
    sub.add_parser("active-run-recover",help="Explicitly abandon an interrupted training claim")
    transfer_probe=sub.add_parser("active-transfer-evaluate",help="Evaluate frozen active policies on a reserved adapter and visual variants")
    transfer_probe.add_argument("id")
    transfer_probe.add_argument("--source",required=True)
    transfer_probe.add_argument("--target",required=True)
    transfer_probe.add_argument("--authorize",action="store_true",required=True)
    active=sub.add_parser("active-learning-train",help="Run matched longer-budget active DQN learning curves")
    active.add_argument("--games",nargs="+",required=True)
    active.add_argument("--horizons",type=int,nargs="+",default=[16,32,64])
    active.add_argument("--episodes",type=int,default=8)
    active.add_argument("--updates",type=int,default=8)
    active.add_argument("--seed",type=int,default=7)
    active_eval=sub.add_parser("active-learning-evaluate",help="Reconstruct all active learning evidence before frozen holdout")
    active_eval.add_argument("id")
    longitudinal=sub.add_parser("longitudinal-train",help="Run a predeclared progressive offline curriculum and freeze learning curves")
    longitudinal.add_argument("--games",nargs="+",required=True)
    longitudinal.add_argument("--horizons",type=int,nargs="+",default=[8,16,24])
    longitudinal.add_argument("--episodes",type=int,default=4)
    longitudinal.add_argument("--updates",type=int,default=8)
    longitudinal.add_argument("--seed",type=int,default=7)
    longitudinal_eval=sub.add_parser("longitudinal-evaluate",help="Reconstruct all curriculum evidence before frozen holdout curves")
    longitudinal_eval.add_argument("id")
    continuous=sub.add_parser("continuous-offline",help="Run explicitly authorized bounded offline exploration with native-terminal resets")
    continuous.add_argument("--game",required=True)
    continuous.add_argument("--authorize",action="store_true",required=True)
    continuous.add_argument("--seconds",type=int,default=30)
    continuous.add_argument("--episodes",type=int,default=4)
    continuous.add_argument("--actions",type=int,default=64)
    continual_create=sub.add_parser("continual-dqn-create",help="Create a recoverable CPU DQN run from verified training sessions")
    continual_create.add_argument("--source",type=Path,required=True)
    continual_create.add_argument("--sessions",nargs="+",required=True)
    continual_create.add_argument("--updates",type=int,default=8)
    continual_create.add_argument("--seed",type=int,default=0)
    continual_append=sub.add_parser("continual-dqn-append",help="Append a verified replay stage at a completed update boundary")
    continual_append.add_argument("--source",type=Path,required=True)
    continual_append.add_argument("--sessions",nargs="+",required=True)
    continual_append.add_argument("--updates",type=int,default=8)
    continual_advance=sub.add_parser("continual-dqn-advance",help="Perform bounded atomic native replay optimizer updates")
    continual_advance.add_argument("--source",type=Path,required=True)
    continual_advance.add_argument("--updates",type=int,default=1)
    sub.add_parser("continual-dqn-status",help="Inspect durable replay and optimizer progress")
    continual_export=sub.add_parser("continual-dqn-export",help="Export a completed stage as a numeric neural checkpoint")
    continual_export.add_argument("--source",type=Path,required=True)
    continual_export.add_argument("--destination",type=Path,required=True)
    subgoals=sub.add_parser("visual-subgoal-fit",help="Mine guarded visual sequence candidates from separate memory stores")
    subgoals.add_argument("--training",type=Path,required=True)
    subgoals.add_argument("--development",type=Path,required=True)
    subgoal_eval=sub.add_parser("visual-subgoal-evaluate",help="Replay frozen candidates and compare actual offline rollouts")
    subgoal_eval.add_argument("id")
    subgoal_eval.add_argument("--training",type=Path,required=True)
    subgoal_eval.add_argument("--development",type=Path,required=True)
    subgoal_eval.add_argument("--authorize",action="store_true",required=True)
    diagnostics=sub.add_parser("experience-diagnostics",help="Inspect verified native training trajectories without modifying the profile")
    diagnostics.add_argument("--sessions",nargs="+",required=True)
    success_corpus=sub.add_parser("success-corpus",help="Summarize distinct native successful training trajectories and causal label ambiguity")
    success_corpus.add_argument("--sessions",nargs="+",required=True)
    semantic_ingest=sub.add_parser("visual-memory-ingest",help="Import a verified native training session into persistent visual knowledge")
    semantic_ingest.add_argument("--source",type=Path,required=True)
    semantic_ingest.add_argument("--session",required=True)
    sub.add_parser("visual-memory-status",help="Inspect persistent visual memory scope and coverage")
    semantic_query=sub.add_parser("visual-memory-query",help="Inspect observed associations for a local PNG")
    semantic_query.add_argument("--frame",type=Path,required=True)
    semantic_query.add_argument("--representation",choices=("exact","spatial","relational"),default="relational")
    semantic_query.add_argument("--limit",type=int,default=16)
    search=sub.add_parser("learning-search-train",help="Run a bounded fresh development-only learning search")
    search.add_argument("--games",nargs="+",required=True)
    search.add_argument("--episodes",type=int,default=4)
    search.add_argument("--steps",type=int,default=24)
    search.add_argument("--repetitions",type=int,default=1)
    search.add_argument("--neural",action="store_true")
    search.add_argument("--external",action="store_true")
    search.add_argument("--authorize-external",action="store_true")
    search_eval=sub.add_parser("learning-search-evaluate",help="Reconstruct all search evidence before independent holdout")
    search_eval.add_argument("id")
    search_eval.add_argument("--authorize-external",action="store_true")
    accel=sub.add_parser("accelerated-dqn-train",help="Train DQN with isolated batched rollouts and explicit CUDA precision")
    accel.add_argument("--episodes",type=int,default=16)
    accel.add_argument("--workers",type=int,default=2)
    accel.add_argument("--batch-size",type=int,default=2)
    accel.add_argument("--seed",type=int,default=0)
    accel.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    accel.add_argument("--precision",choices=("fp32","fp16","bf16"),default="fp32")
    accel.add_argument("--gpu-mib",type=int,default=512)
    tune=sub.add_parser("tuning-train",help="Bounded neural algorithm and hyperparameter search")
    tune.add_argument("--workers",type=worker_arg,default=2)
    tune.add_argument("--seed",type=int,default=0)
    tune.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    tune_eval=sub.add_parser("tuning-evaluate",help="Validate development selection and frozen holdout performance")
    tune_eval.add_argument("id")
    tune_eval.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    for command in ("batch-collect","batch-benchmark"):
        batch=sub.add_parser(command,help="Frozen shared neural inference across isolated workers")
        batch.add_argument("--source",type=Path,required=True)
        batch.add_argument("checkpoint")
        batch.add_argument("--workers",type=worker_arg,default=2)
        batch.add_argument("--episodes",type=int,default=8)
        batch.add_argument("--batch-size",type=int,default=2)
        batch.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    for command in ("parallel-collect","parallel-benchmark"):
        parallel=sub.add_parser(command,help="Bounded isolated offline rollout workers")
        parallel.add_argument("--workers",type=worker_arg,default=2)
        parallel.add_argument("--episodes",type=int,default=8)
        parallel.add_argument("--seed",type=int,default=0)
    transfer=sub.add_parser("transfer-train",help="Validate cross-game candidates against a scratch learner")
    transfer.add_argument("--library",type=Path,required=True)
    transfer_eval=sub.add_parser("transfer-evaluate",help="Evaluate frozen transfer candidates on holdout layouts")
    transfer_eval.add_argument("id")
    for command in ("knowledge-export","knowledge-list","knowledge-search"):
        knowledge = sub.add_parser(command,help="Inspect or explicitly export candidate-only global declarative skills")
        knowledge.add_argument("--library",type=Path,required=True)
        if command=="knowledge-export":
            knowledge.add_argument("--game",choices=game_choices,required=True)
            knowledge.add_argument("--version",type=int,required=True)
        elif command=="knowledge-list":
            knowledge.add_argument("--source-game",choices=game_choices)
        else:
            knowledge.add_argument("--target-game",choices=game_choices,required=True)
            knowledge.add_argument("screenshot",type=Path)
    replay_import = sub.add_parser("replay-import", help="Import a completed local training recording")
    replay_import.add_argument("session")
    sub.add_parser("replay-status", help="Inspect the persistent training replay buffer")
    replay_sample = sub.add_parser("replay-sample", help="Inspect seeded native-reward replay samples")
    replay_sample.add_argument("--count", type=int, default=8)
    replay_sample.add_argument("--seed", type=int, default=0)
    for command in ("selfplay-train","selfplay-evaluate","selfplay-list"):
        duel = sub.add_parser(command,help="Frozen-generation role-balanced self-play")
        if command=="selfplay-train":
            duel.add_argument("--generations",type=int,default=2)
            duel.add_argument("--matches",type=int,default=256)
            duel.add_argument("--seed",type=int,default=0)
        elif command=="selfplay-evaluate":
            duel.add_argument("--split",choices=("development","holdout"),default="holdout")
        if command!="selfplay-list":
            duel.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    for command in ("demonstration-record","demonstration-list","imitation-train","imitation-evaluate"):
        imitation = sub.add_parser(command,help="Record or learn from reserved offline demonstrations")
        imitation.add_argument("--game",choices=("neural-chain","actor-challenge"),required=True)
        if command=="demonstration-record":
            imitation.add_argument("--split",choices=("train","development"),required=True)
            imitation.add_argument("--seed",type=int,required=True)
            source=imitation.add_mutually_exclusive_group(required=True)
            source.add_argument("--operator-actions",type=Path)
            source.add_argument("--teacher-profile",type=Path)
            imitation.add_argument("--teacher-checkpoint")
        elif command=="imitation-train":
            imitation.add_argument("--seed",type=int,default=0)
            imitation.add_argument("--epochs",type=int,default=40)
            imitation.add_argument("--device",choices=("cpu","cuda"),default="cpu")
        elif command=="imitation-evaluate":
            imitation.add_argument("id")
            imitation.add_argument("--split",choices=("development","holdout"),default="holdout")
            imitation.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    for command in ("actor-train","actor-evaluate"):
        actor = sub.add_parser(command,help="Reserved parameterized-action actor-critic benchmark")
        actor.add_argument("--device",choices=("cpu","cuda"),default="cpu")
        if command=="actor-train":
            actor.add_argument("--episodes",type=int,default=512)
            actor.add_argument("--seed",type=int,default=0)
        else:
            actor.add_argument("id")
            actor.add_argument("--split",choices=("development","holdout"),default="holdout")
    for command in ("dqn-train","dqn-evaluate"):
        dqn = sub.add_parser(command,help="Reserved native delayed-reward DQN benchmark")
        dqn.add_argument("--device",choices=("cpu","cuda"),default="cpu")
        if command=="dqn-train":
            dqn.add_argument("--episodes",type=int,default=80)
            dqn.add_argument("--seed",type=int,default=0)
        else:
            dqn.add_argument("id")
            dqn.add_argument("--split",choices=("development","holdout"),default="holdout")
    for command in ("neural-fit","neural-evaluate"):
        neural = sub.add_parser(command, help="Optional offline neural key policy")
        neural.add_argument("--game",choices=("stages","gates","platformer","workshop"),required=True)
        neural.add_argument("--device",choices=("cpu","cuda"),default="cpu")
        if command=="neural-fit":
            neural.add_argument("--seed",type=int,default=0)
            neural.add_argument("--epochs",type=int,default=30)
            neural.add_argument("--batch",type=int,default=32)
        else:
            neural.add_argument("id")
            neural.add_argument("--split",choices=("development","holdout"),default="holdout")
            neural.add_argument("--steps",type=int,default=12)
    from .external_games import EXTERNAL_GAMES
    for command in ("external-train", "external-evaluate"):
        external = sub.add_parser(command, help="Run an explicitly authorized offline third-party environment")
        external.add_argument("--game", choices=tuple(EXTERNAL_GAMES), required=True)
        external.add_argument("--steps", type=int, default=40)
        external.add_argument("--authorize", action="store_true", required=True)
        if command == "external-train":
            external.add_argument("--episodes", type=int, default=100)
        else:
            external.add_argument("--split", choices=("development","holdout"), default="holdout")
    compare = sub.add_parser("external-compare-train",help="Train paired exact/coarse visual policies on an actual external game")
    compare.add_argument("--game",choices=tuple(EXTERNAL_GAMES),required=True)
    compare.add_argument("--episodes",type=int,default=8)
    compare.add_argument("--steps",type=int,default=32)
    compare.add_argument("--authorize",action="store_true",required=True)
    compare_eval = sub.add_parser("external-compare-evaluate",help="Replay training/development and compare frozen external policies")
    compare_eval.add_argument("id")
    compare_eval.add_argument("--authorize",action="store_true",required=True)
    external_report = sub.add_parser("external-report", help="Inspect a persisted external evaluation audit")
    external_report.add_argument("id")
    credit_train = sub.add_parser("credit-train", help="Learn from complete native reward trajectories")
    credit_train.add_argument("--game", choices=("tictactoe", "platformer", "workshop"), required=True)
    credit_train.add_argument("--episodes", type=int, default=16)
    credit_train.add_argument("--steps", type=int, default=40)
    credit_eval = sub.add_parser("credit-evaluate", help="Evaluate a frozen credit policy")
    credit_eval.add_argument("--game", choices=("tictactoe", "platformer", "workshop"), required=True)
    credit_eval.add_argument("--split", choices=("development", "holdout"), default="holdout")
    credit_eval.add_argument("--steps", type=int, default=40)
    credit_eval.add_argument("--checkpoint", help="Evaluate a frozen checkpoint ID or selected instead of current training state")
    pair = sub.add_parser("checkpoint-compare", help="Compare two exact offline Tic-Tac-Toe checkpoint IDs")
    pair.add_argument("--game", choices=("tictactoe",), required=True)
    pair.add_argument("--incumbent", required=True, metavar="SHA256")
    pair.add_argument("--challenger", required=True, metavar="SHA256")
    pair.add_argument("--split", choices=("development", "holdout"), required=True)
    pair.add_argument("--steps", type=int, required=True)
    for command in ("checkpoint-save", "checkpoint-list", "checkpoint-select"):
        cp = sub.add_parser(command, help="Manage immutable offline credit-policy snapshots")
        cp.add_argument("--game", choices=("tictactoe", "platformer", "workshop"), required=True)
        if command == "checkpoint-list":
            cp.add_argument("--audit", action="store_true", help="Check all selections and checkpoint payloads read-only")
        if command == "checkpoint-select":
            cp.add_argument("id")
            cp.add_argument("--expected-generation", type=int, required=True)
            cp.add_argument("--confirm", action="store_true", required=True)
    reserved = sub.add_parser("benchmark-train", help="Train on reserved seeds in a new profile")
    reserved.add_argument("--game", choices=("tictactoe", "platformer", "workshop"), required=True)
    reserved.add_argument("--steps", type=int, default=40)
    suite = sub.add_parser("benchmark-suite", help="Evaluate a frozen champion on reserved public seeds")
    suite.add_argument("--game", choices=("tictactoe", "platformer", "workshop"), required=True)
    suite.add_argument("--split", choices=("development", "holdout"), default="holdout")
    suite.add_argument("--steps", type=int, default=40)
    for command in ("benchmark-v2-train", "benchmark-v2-evaluate"):
        v2 = sub.add_parser(command, help="Run the independent visual relay benchmark")
        v2.add_argument("--steps", type=int, default=12)
        if command == "benchmark-v2-evaluate":
            v2.add_argument("--split", choices=("development", "holdout"), default="holdout")
    demo = sub.add_parser("train-demo", help="Train and benchmark using an offline visual test game")
    demo.add_argument("--game", choices=game_choices, default="stages")
    demo.add_argument("--iterations", type=int, default=2)
    demo.add_argument("--episodes", type=int, default=4)
    demo.add_argument("--explorer", choices=("finite", "adaptive", "relative"),
                      help="Offline extended-action policy (default: relative for anchors/moving, adaptive for markers/tictactoe, finite for targets)")
    demo.add_argument("--resume-explorer", action="store_true", help="Persist offline adaptive/relative trial memory across invocations")
    demo.add_argument("--endpoint", help="Optional real OpenAI-compatible vision endpoint")
    demo.add_argument("--model", help="Model identifier for the endpoint")
    demo.add_argument("--max-calls", type=int, default=200)
    demo.add_argument("--max-age", type=float, default=30)
    demo.add_argument("--evaluation-seeds", type=lambda s: tuple(int(v) for v in s.split(",")))
    demo.add_argument("--allow-efficient-ties", action="store_true")
    demo.add_argument("--authorize", action="store_true", help="Use the stored endpoint and send synthetic screenshots")
    demo.add_argument("--offline", action="store_true", help="Ignore a stored endpoint")
    register = sub.add_parser("model-register", help="Save a non-secret model configuration in this profile")
    register.add_argument("--endpoint", required=True)
    register.add_argument("--model", required=True)
    register.add_argument("--key-env", default="CV_PLAY_API_KEY")
    sub.add_parser("model-show", help="Show the profile model configuration (never the key)")
    sub.add_parser("model-clear", help="Remove the stored model configuration")
    check = sub.add_parser("model-check", help="Check authentication and synthetic vision")
    check.add_argument("--endpoint")
    check.add_argument("--model")
    check.add_argument("--authorize", action="store_true", required=True)
    perceive = sub.add_parser("perceive", help="Describe a selected local screenshot")
    perceive.add_argument("frame", type=Path)
    perceive.add_argument("--compare", type=Path)
    perceive.add_argument("--ignore-color", action="store_true")
    perceive.add_argument("--endpoint")
    perceive.add_argument("--model")
    perceive.add_argument("--authorize", action="store_true")
    sub.add_parser("versions", help="Inspect champion history")
    rollback = sub.add_parser("rollback", help="Restore a historical champion as a new version")
    rollback.add_argument("version", type=int)
    rollback.add_argument("--confirm", action="store_true", required=True)
    play = sub.add_parser("play-demo", help="Play using the persisted champion without a model")
    play.add_argument("--game", choices=game_choices, default="stages")
    play.add_argument("--seed", type=int, default=0)
    job_create = sub.add_parser("training-create", help="Create a durable offline reference training job")
    job_create.add_argument("--game", choices=game_choices, required=True)
    job_create.add_argument("--iterations", type=int, default=2)
    job_create.add_argument("--episodes", type=int, default=4)
    job_create.add_argument("--steps", type=int, default=20)
    job_create.add_argument("--explorer", choices=("adaptive", "relative"))
    job_create.add_argument("--autonomous", action="store_true", help="Run bounded experiments and weakness analysis each iteration")
    job_create.add_argument("--allow-efficient-ties", action="store_true")
    job_run = sub.add_parser("training-run", help="Run or resume bounded training iterations")
    job_run.add_argument("id")
    job_run.add_argument("--game", choices=game_choices, required=True)
    job_run.add_argument("--limit", type=int, default=1)
    sub.add_parser("training-list", help="List recent training jobs")
    for command in ("training-show", "training-pause", "training-cancel", "training-recover"):
        job = sub.add_parser(command)
        job.add_argument("id")
        if command == "training-recover":
            job.add_argument("--confirm", action="store_true", required=True)
    for command in ("plan-play-demo", "plan-benchmark"):
        plan_parser = sub.add_parser(command, help="Execute or benchmark a bounded declarative plan")
        plan_parser.add_argument("spec", type=Path)
        plan_parser.add_argument("--game", choices=game_choices, required=True)
        plan_parser.add_argument("--steps", type=int, default=30)
        if command == "plan-play-demo":
            plan_parser.add_argument("--seed", type=int, default=0)
    recovery = sub.add_parser("recovery-play", help="Run a hierarchy with bounded alternative recovery")
    recovery.add_argument("plan", type=Path)
    recovery.add_argument("--game", choices=game_choices, required=True)
    recovery.add_argument("--seed", type=int, default=0)
    recovery.add_argument("--steps", type=int, default=32)
    recovery.add_argument("--recoveries", type=int, default=3)
    recovery.add_argument("--benchmark", action="store_true", help="Compare against original hierarchy on paired seeds")
    for command in ("hierarchy-play-demo", "hierarchy-benchmark"):
        hp = sub.add_parser(command, help="Execute or benchmark a bounded hierarchy")
        hp.add_argument("spec", type=Path)
        hp.add_argument("--game", choices=game_choices, required=True)
        hp.add_argument("--steps", type=int, default=32)
        if command == "hierarchy-play-demo":
            hp.add_argument("--seed", type=int, default=0)
    planner = sub.add_parser("hierarchy-generate", help="Propose an unverified hierarchy from champion skills")
    planner.add_argument("--game", choices=game_choices, required=True)
    planner.add_argument("--seed", type=int, default=0)
    planner.add_argument("--goal")
    planner.add_argument("--endpoint")
    planner.add_argument("--model")
    planner.add_argument("--authorize", action="store_true", required=True)
    select = sub.add_parser("policy-select", help="Benchmark and select frozen approved policies")
    select.add_argument("--game", choices=game_choices, required=True)
    select.add_argument("--image")
    select.add_argument("--tool", action="append", default=[])
    select.add_argument("--plan", type=Path, action="append", default=[])
    select.add_argument("--hierarchy", type=Path, action="append", default=[])
    select.add_argument("--steps", type=int, default=32)
    policy_play = sub.add_parser("policy-play-demo", help="Play the selected frozen policy")
    policy_play.add_argument("--game", choices=game_choices, required=True)
    policy_play.add_argument("--image")
    policy_play.add_argument("--seed", type=int, default=0)
    policy_play.add_argument("--steps", type=int, default=32)
    policy_reset = sub.add_parser("policy-reset", help="Explicitly reset to the declarative champion")
    policy_reset.add_argument("--game", choices=game_choices, required=True)
    policy_reset.add_argument("--confirm", action="store_true", required=True)
    sub.add_parser("policy-list", help="Inspect selected policy versions and benchmarks")
    reward = sub.add_parser("reward-discover", help="Fit and validate an offline visual reward proxy")
    reward.add_argument("--development", action="append", required=True)
    reward.add_argument("--holdout", action="append", required=True)
    sub.add_parser("reward-list", help="List recent reward validation reports")
    reward_show = sub.add_parser("reward-show", help="Inspect a reward validation report")
    reward_show.add_argument("id")
    reward_predict = sub.add_parser("reward-predict", help="Apply a validated proxy to two local PNG files")
    reward_predict.add_argument("id")
    reward_predict.add_argument("before", type=Path)
    reward_predict.add_argument("after", type=Path)
    sub.add_parser("knowledge", help="Inspect recent evidence and active champion")
    analysis = sub.add_parser("analyze", help="Analyze a recorded session")
    analysis.add_argument("session")
    for command in ("planning-train","planning-evaluate"):
        planning = sub.add_parser(command,help="Train a native-feedback curriculum or evaluate a frozen simulator planner")
        planning.add_argument("id")
    for command in ("simulator-generate","simulator-evaluate"):
        sim = sub.add_parser(command,help="Generate or validate a bounded learned transition simulator")
        sim.add_argument("id")
    sub.add_parser("world-train",help="Learn a bounded visual transition model from reserved native observations")
    world_eval = sub.add_parser("world-evaluate",help="Evaluate a frozen learned world model on reserved holdout data")
    world_eval.add_argument("id")
    sub.add_parser("objective-discover",help="Discover candidate native-associated visual objectives on reserved offline data")
    obj_eval = sub.add_parser("objective-evaluate",help="Evaluate frozen objective cues on reserved holdout data")
    obj_eval.add_argument("id")
    operator_demo=sub.add_parser("operator-demo-record",help="Record explicit human key choices in a registered offline game")
    operator_demo.add_argument("--game",required=True)
    operator_demo.add_argument("--split",choices=("train","development","holdout"),required=True)
    operator_demo.add_argument("--seed",type=int,required=True)
    operator_demo.add_argument("--steps",type=int,default=32)
    operator_demo.add_argument("--authorize",action="store_true",required=True)
    operator_fit=sub.add_parser("operator-imitation-fit",help="Fit abstaining operator action suggestions")
    operator_fit.add_argument("--recordings",type=Path,required=True)
    operator_fit.add_argument("--train",type=Path,required=True)
    operator_fit.add_argument("--development",type=Path,required=True)
    operator_eval=sub.add_parser("operator-imitation-validate",help="Evaluate frozen suggestions on separate human recordings")
    operator_eval.add_argument("id")
    operator_eval.add_argument("--recordings",type=Path,required=True)
    operator_eval.add_argument("--holdout",type=Path,required=True)
    lifecycle_fit = sub.add_parser("visual-lifecycle-fit",help="Fit abstaining screen-phase recognition")
    lifecycle_fit.add_argument("--recordings",type=Path,required=True)
    lifecycle_fit.add_argument("--train",type=Path,required=True)
    lifecycle_fit.add_argument("--development",type=Path,required=True)
    lifecycle_eval = sub.add_parser("visual-lifecycle-validate",help="Validate frozen phase and restart candidates")
    lifecycle_eval.add_argument("id")
    lifecycle_eval.add_argument("--recordings",type=Path,required=True)
    lifecycle_eval.add_argument("--holdout",type=Path,required=True)
    recorded_scan = sub.add_parser("visual-objective-scan",help="Discover unlabeled visual changes in local engine recordings")
    recorded_scan.add_argument("--sessions",nargs="+",required=True)
    recorded_fit = sub.add_parser("visual-objective-fit",help="Fit visual cues from explicit operator annotations")
    recorded_fit.add_argument("--recordings",type=Path,required=True)
    recorded_fit.add_argument("--train",type=Path,required=True)
    recorded_fit.add_argument("--development",type=Path,required=True)
    recorded_eval = sub.add_parser("visual-objective-validate",help="Validate frozen cues against independent operator annotations")
    recorded_eval.add_argument("id")
    recorded_eval.add_argument("--recordings",type=Path,required=True)
    recorded_eval.add_argument("--holdout",type=Path,required=True)
    tracking = sub.add_parser("track-session", help="Track uncertain local visual object identities in a completed recording")
    tracking.add_argument("session")
    temporal = sub.add_parser("temporal-analyze", help="Analyze observation history and visual effects")
    temporal.add_argument("session")
    discovery_import = sub.add_parser("discovery-import", help="Import a completed native training recording")
    discovery_import.add_argument("session")
    discovery_import.add_argument("--game", required=True, help="Local per-game discovery identifier")
    state_index = sub.add_parser("discovery-state-index", help="Index visual states from imported evidence")
    state_index.add_argument("session")
    state_audit = sub.add_parser("discovery-state-audit", help="Check discovery index structure without repairing it")
    state_audit.add_argument("--check-rebuild-order", action="store_true",
                             help="Check if current indexed owners could coexist under a first-writer order")
    state_query = sub.add_parser("discovery-state-query", help="Query scoped local visual-state candidates")
    state_query.add_argument("session")
    state_query.add_argument("png", type=Path)
    state_query.add_argument("--context")
    route = sub.add_parser("discovery-route", help="Suggest a route from repeated indexed screen transitions")
    route.add_argument("--sessions", nargs="+", required=True)
    route.add_argument("--start", required=True)
    route.add_argument("--goal", required=True)
    route.add_argument("--max-hops", type=int, default=6)
    health = sub.add_parser("profile-health", help="Check an idle profile without creating it")
    health.add_argument("--quota-mib", type=int, default=1024)
    integration_parser = sub.add_parser("integration-validate", help="Run bounded local, synthetic vision and supervised Windows diagnostics")
    integration_parser.add_argument("--samples", type=int, default=3)
    integration_parser.add_argument("--model-probe", action="store_true")
    integration_parser.add_argument("--authorize-model", action="store_true")
    integration_parser.add_argument("--endpoint")
    integration_parser.add_argument("--model")
    integration_parser.add_argument("--hwnd", type=int)
    integration_parser.add_argument("--authorize-window", action="store_true")
    integration_parser.add_argument("--test-key")
    integration_parser.add_argument("--stop-file", type=Path)
    native = sub.add_parser("windows-check", help="Supervised local capture and optional test tap")
    native.add_argument("--hwnd", type=int, required=True)
    native.add_argument("--test-key")
    native.add_argument("--authorize", action="store_true", required=True)
    sub.add_parser("windows", help="List available Windows game windows")
    sub.add_parser("wayland-check",help="Read-only experimental Wayland portal capability diagnostic; no session or input")
    consent=sub.add_parser("wayland-session-check",help="Experimental operator-approved single-window portal metadata handshake; closes immediately")
    consent.add_argument("--authorize",action="store_true",required=True)
    consent.add_argument("--seconds",type=int,choices=range(1,61),default=30,metavar="1..60")
    readiness=sub.add_parser("native-check",help="Read-only native Linux server prerequisites, no capture or input")
    readiness.add_argument("--backend",choices=("linux-x11",),required=True)
    targets=sub.add_parser("native-targets",help="List visible targets for an explicit native backend")
    targets.add_argument("--backend",choices=("windows","linux-x11"),required=True)
    for command in ("reactive-demo", "reactive-live"):
        reactive = sub.add_parser(command, help="Run bounded local reactive skills without a model")
        reactive.add_argument("--skills", type=Path, required=True)
        reactive.add_argument("--seconds", type=float, default=10)
        reactive.add_argument("--interval-ms", type=int, default=50)
        reactive.add_argument("--max-age-ms", type=int, default=100)
        reactive.add_argument("--max-actions", type=int, default=32)
        reactive.add_argument("--stop-file", type=Path)
        if command == "reactive-demo":
            reactive.add_argument("--seed", type=int, default=0)
        else:
            reactive.add_argument("--hwnd", type=int, required=True)
            reactive.add_argument("--keys", default="", help="Optional comma-separated authorized keys")
            reactive.add_argument("--actions", default="")
            reactive.add_argument("--buttons", default="")
            reactive.add_argument("--authorize", action="store_true", required=True)
    live = sub.add_parser("live", help="Experimental foreground Windows gameplay")
    live.add_argument("--hwnd", type=int, required=True)
    live.add_argument("--stop-file", type=Path, help="Absolute path of a cooperative stop sentinel")
    live.add_argument("--keys", default="", help="Optional comma-separated authorized keys")
    live.add_argument("--actions", default="", help="Opt-in comma-separated hold,chord,move,click,scroll,drag")
    live.add_argument("--buttons", default="", help="Explicit mouse button allowlist, e.g. left,right")
    live.add_argument("--goal", required=True)
    live.add_argument("--endpoint", help="OpenAI-compatible base URL, typically ending in /v1")
    live.add_argument("--model")
    live.add_argument("--steps", type=int, default=10)
    live.add_argument("--temporal-samples", type=int, choices=range(5), default=0)
    live.add_argument("--learn", action="store_true", help="Record hypotheses and evidence")
    live.add_argument("--objective", type=Path, help="Optional user-configured visual objective JSON (experimental proxy)")
    live.add_argument("--authorize", action="store_true", help="Authorize selected input capabilities and sending game screenshots to the selected endpoint")
    queue = sub.add_parser("experiment-queue", help="Queue a controlled experiment JSON")
    queue.add_argument("spec", type=Path)
    propose = sub.add_parser("experiment-propose", help="Queue trials for existing native candidate skills")
    propose.add_argument("--game", choices=game_choices, required=True)
    mechanics = sub.add_parser("mechanics-discover", help="Generate and test bounded multi-action hypotheses")
    mechanics.add_argument("--game", choices=game_choices, required=True)
    mechanics.add_argument("--length", type=int, default=2)
    mechanics.add_argument("--limit", type=int, default=8)
    mechanics.add_argument("--trials", type=int, default=2)
    mechanics.add_argument("--refine", help="Continue an offline experiment with untested sequences")
    mechanics.add_argument("--endpoint")
    mechanics.add_argument("--model")
    mechanics.add_argument("--authorize", action="store_true", help="Authorize sending a synthetic screenshot to the configured endpoint")
    sub.add_parser("mechanics-list", help="List completed mechanics experiments")
    mechanics_show = sub.add_parser("mechanics-show", help="Inspect a mechanics experiment")
    mechanics_show.add_argument("id")
    hypotheses = sub.add_parser("hypothesis-discover", help="Schedule tests for recorded visual hypotheses")
    hypotheses.add_argument("--game", choices=game_choices, required=True)
    hypotheses.add_argument("--limit", type=int, default=20)
    hypotheses.add_argument("--trials", type=int, default=6)
    hypothesis_run = sub.add_parser("hypothesis-run", help="Run pending controlled hypothesis trials")
    hypothesis_run.add_argument("--game", choices=game_choices, required=True)
    hypothesis_run.add_argument("--limit", type=int, default=1)
    hypothesis_run.add_argument("--discover", action="store_true")
    sub.add_parser("hypothesis-list", help="Inspect hypothesis lifecycle and evidence")
    sub.add_parser("experiments", help="List experiment status and trial results")
    run = sub.add_parser("experiment-run", help="Run or resume a resettable reference experiment")
    run.add_argument("id")
    run.add_argument("--game", choices=game_choices, required=True)
    run.add_argument("--limit", type=int, default=1)
    recover = sub.add_parser("experiment-recover", help="Recover an abandoned trial claim")
    recover.add_argument("id")
    recover.add_argument("--confirm-worker-stopped", action="store_true", required=True)
    stage = sub.add_parser("tool-stage", help="Register an unapproved Python source version")
    stage.add_argument("name")
    stage.add_argument("source", type=Path)
    stage.add_argument("--contract", choices=("screenshot-key-v1", "screenshot-action-v2"), default="screenshot-key-v1")
    generate = sub.add_parser("tool-generate", help="Ask a vision model for an unapproved Python source version")
    generate.add_argument("name")
    generate.add_argument("frame", type=Path)
    generation_scope = generate.add_mutually_exclusive_group(required=True)
    generation_scope.add_argument("--keys")
    generation_scope.add_argument("--capabilities", type=Path)
    generate.add_argument("--goal", required=True)
    generate.add_argument("--endpoint")
    generate.add_argument("--model")
    generate.add_argument("--authorize", action="store_true", required=True)
    sub.add_parser("tools", help="List tool versions and approvals")
    inspect = sub.add_parser("tool-inspect", help="Inspect tool source and validation reports")
    inspect.add_argument("id")
    validate = sub.add_parser("tool-validate", help="Run independent screenshot fixtures in Docker")
    validate.add_argument("id")
    validate.add_argument("fixtures", type=Path)
    validate.add_argument("--image", required=True)
    validate.add_argument("--capabilities", type=Path)
    approve = sub.add_parser("tool-approve", help="Approve a specific successful validation")
    approve.add_argument("id")
    approve.add_argument("validation")
    approve.add_argument("--confirm", action="store_true", required=True)
    revoke = sub.add_parser("tool-revoke", help="Revoke tool approval")
    revoke.add_argument("id")
    invoke = sub.add_parser("tool-run", help="Return an approved tool's proposed key without executing game input")
    invoke.add_argument("id")
    invoke.add_argument("frame", type=Path)
    invocation_scope = invoke.add_mutually_exclusive_group(required=True)
    invocation_scope.add_argument("--keys")
    invocation_scope.add_argument("--capabilities", type=Path)
    invoke.add_argument("--image", required=True)
    toolplay = sub.add_parser("tool-play-demo", help="Use an approved Python tool in a resettable reference game")
    toolplay.add_argument("id")
    toolplay.add_argument("--game", choices=game_choices, required=True)
    toolplay.add_argument("--seed", type=int, default=0)
    toolplay.add_argument("--steps", type=int, default=10)
    toolplay.add_argument("--image", required=True)
    refine = sub.add_parser("tool-refine", help="Repair a candidate on development fixtures, then validate on a separate holdout")
    refine.add_argument("id")
    refine.add_argument("name")
    refine.add_argument("development", type=Path)
    refine.add_argument("holdout", type=Path)
    refine.add_argument("--capabilities", type=Path, help="Required exact scope for action-v2 tools")
    refine.add_argument("--image", required=True)
    refine.add_argument("--goal", required=True)
    refine.add_argument("--endpoint")
    refine.add_argument("--model")
    refine.add_argument("--max-repairs", type=int, default=3, help="Maximum logical repair requests (1–5); HTTP retries are separately bounded")
    refine.add_argument("--authorize", action="store_true", required=True)
    benchmark = sub.add_parser("tool-benchmark", help="Benchmark an approved tool against the frozen declarative champion")
    benchmark.add_argument("id")
    benchmark.add_argument("--game", choices=game_choices, required=True)
    benchmark.add_argument("--image", required=True)
    benchmark.add_argument("--steps", type=int, default=10)
    sub.add_parser("tool-workflows", help="List recent tool repair and benchmark runs")
    workflow = sub.add_parser("tool-workflow", help="Inspect a tool workflow audit record")
    workflow.add_argument("id")
    for model_parser in (demo, live, generate, refine, register, check, planner, perceive, mechanics, integration_parser, skill_refine, hybrid_live):
        model_parser.add_argument("--timeout", type=float, default=None)
        model_parser.add_argument("--deadline", type=float, default=None)
        model_parser.add_argument("--retries", type=int, default=None)
        mode = model_parser.add_mutually_exclusive_group()
        mode.add_argument("--structured-json", action=argparse.BooleanOptionalAction, default=None)
        mode.add_argument("--structured-json-mode", choices=("off","auto","required"))
        model_parser.add_argument("--reasoning-effort", choices=("auto","off","low","medium","high"))
        model_parser.add_argument("--reasoning-backend", choices=("auto","reasoning_effort","reasoning","chat_template_kwargs"))
        model_parser.add_argument("--max-tokens", type=int)
        model_parser.add_argument("--max-retry-tokens", type=int)
        model_parser.add_argument("--adaptive-tokens", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args(argv)
    if args.command in ("live","hybrid-live","reactive-live"):
        from .actions import ActionCapabilities
        try:
            scope=ActionCapabilities(tuple(k.strip().lower() for k in args.keys.split(",") if k.strip()),
                                     tuple(k.strip() for k in args.actions.split(",") if k.strip()),
                                     tuple(k.strip() for k in args.buttons.split(",") if k.strip()))
            if not scope.keys and not scope.extended:
                raise ValueError("At least one input capability is required")
        except ValueError as exc:
            parser.error(str(exc))
    if args.command=="resource-plan" or getattr(args,"workers",None)=="auto":
        from .resources import discover,plan
        import sys
        try:
            device=getattr(args,"device","cpu")
            snapshot=discover(cuda=device=="cuda")
            allocation=plan(snapshot,episodes=getattr(args,"episodes",64),workers=args.workers,
                            device=device,worker_mib=getattr(args,"worker_mib",256),
                            memory_budget_mib=getattr(args,"memory_budget_mib",None),
                            gpu_mib=getattr(args,"gpu_mib",256))
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        if args.command=="resource-plan":
            print(json.dumps(dict(resources=snapshot,plan=allocation),indent=2))
            return
        args.workers=allocation["workers"]
        if hasattr(args,"batch_size"):
            args.batch_size=min(args.batch_size,args.workers)
        print(json.dumps(dict(resource_plan=allocation)),file=sys.stderr)
    if args.command=="system-qualify":
        from .system_qualification import qualify_system
        try:
            report=qualify_system(requests=args.requests,frames=args.frames)
        except (ValueError,RuntimeError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        if not report["passed"]:
            raise SystemExit(1)
        return
    if args.command == "qualification-discovery-route":
        if args.profile != Path(".cv-play/demo"):
            parser.error("Route qualification creates only its own disposable profile")
        from .discovery_route_qualification import qualify_fixture
        try:
            report = qualify_fixture()
        except (ValueError, OSError, RuntimeError):
            parser.error("Offline route qualification could not complete")
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
        return
    if args.command == "qualification-control-memory":
        if args.profile != Path(".cv-play/demo"):
            parser.error("Control memory measurement only uses its own disposable profiles")
        from .discovery_probe_fixture import measure_fixture
        try:
            report = measure_fixture()
        except (ValueError, OSError, RuntimeError):
            parser.error("Offline control memory measurement could not complete")
        print(json.dumps(report, indent=2))
        if not report["complete"]:
            raise SystemExit(1)
        return
    if args.command == "qualification-learned-catalog":
        if args.profile != Path(".cv-play/demo"):
            parser.error("Learned catalog qualification uses only its own disposable profiles")
        from .learned_catalog_qualification import qualify_fixture
        try:
            report = qualify_fixture()
        except (ValueError, OSError, RuntimeError, TypeError, KeyError, ImportError):
            parser.error("Offline learned catalog qualification could not complete; requires cv-play[external] and dummy SDL video/audio")
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
        return
    if args.command in ("qualification-train","qualification-evaluate"):
        from .qualification import train_suite,evaluate_suite,GAMES
        if args.profile.resolve()==Path(".cv-play/demo").resolve():
            parser.error("Specify a separate qualification profile")
        try:
            report=(train_suite(args.profile,games=args.games or tuple(GAMES),steps=args.steps)
                    if args.command=="qualification-train" else evaluate_suite(args.profile,args.id))
        except (ValueError,RuntimeError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command in ("qualification-compare-train","qualification-compare-evaluate"):
        from .qualification_v2 import train_comparison,evaluate_comparison,GAMES,CLASSICAL
        if args.profile.resolve()==Path(".cv-play/demo").resolve():
            parser.error("Specify a separate comparison profile")
        try:
            report=(train_comparison(args.profile,games=args.games or tuple(GAMES),
                                     algorithms=args.algorithms or CLASSICAL,episodes=args.episodes,
                                     steps=args.steps,repetitions=args.repetitions)
                    if args.command=="qualification-compare-train" else evaluate_comparison(args.profile,args.id))
        except (ValueError,RuntimeError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command.startswith("qualification-unified-"):
        from .unified_learning import UnifiedRun,GAMES
        if args.profile.resolve()==Path(".cv-play/demo").resolve():
            parser.error("Specify a separate unified qualification profile")
        try:
            if args.command=="qualification-unified-create":
                report=UnifiedRun.create(args.profile,games=args.games or tuple(GAMES),
                       episodes=args.episodes,steps=args.steps,repetitions=args.repetitions,
                       neural=args.neural).status()
            elif args.command=="qualification-unified-advance":
                report=UnifiedRun(args.profile).advance(holdout=args.holdout)
            else:
                run=UnifiedRun(args.profile)
                report=run.detail(args.game) if args.game else run.status()
        except (ValueError,RuntimeError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command=="workspace-storage":
        from .workspace_storage import usage,backup,verify,restore,retention,lease
        if args.route_pins is not None and args.operation!="recording-retention-plan":
            parser.error("--route-pins is only available for recording-retention-plan")
        try:
            if args.operation=="usage":
                with lease(args.workspace):
                    report=usage(args.workspace)
            elif args.operation in ("frame-dedup-plan","frame-dedup","frame-dedup-recover"):
                from .frame_dedup import plan,apply,recover
                if args.operation=="frame-dedup-plan":
                    report=plan(args.workspace)
                elif args.operation=="frame-dedup-recover":
                    report=recover(args.workspace)
                else:
                    report=apply(args.workspace,confirm=args.confirm_plan)
            elif args.operation=="recording-retention-plan":
                from .recording_retention import plan
                with lease(args.workspace):
                    report=plan(args.workspace,keep=args.keep,days=args.older_than_days,route_pins=args.route_pins)
            elif args.backup is None:
                parser.error("--backup is required for this operation")
            elif args.operation=="backup":
                report=backup(args.workspace,args.backup)
            elif args.operation=="verify":
                result=verify(args.backup)
                report=dict(id=result["id"],verified=True,files=len(result["members"]))
            elif args.operation=="restore":
                report=restore(args.backup,args.workspace)
            else:
                report=retention(args.backup,keep=args.keep)
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command=="serve":
        from .app_service import serve
        try:
            serve(args.workspace,args.port,enable_native=args.enable_native,live_recording_quota_mib=args.live_recording_quota_mib,live_min_free_mib=args.live_min_free_mib)
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        return
    if args.command == "compare-moving-frozen-offline":
        from .moving_frozen_comparison import compare
        if args.profile != Path(".cv-play/demo"):
            parser.error("Frozen comparison takes pinned snapshots, not a profile")
        try:
            report = compare(args.incumbent, args.incumbent_sha256, args.challenger, args.challenger_sha256,
                             moving_domain=args.moving_domain, authorize=args.authorize)
        except ValueError as exc:
            parser.error(str(exc))
        except (OSError, RuntimeError):
            parser.error("Could not complete the offline Moving comparison")
        print(json.dumps(report, indent=2))
        return
    if args.command in ("freeze-moving-offline", "play-moving-frozen-offline"):
        import sqlite3
        from hashlib import sha256
        from .frozen_mixed_play import export_snapshot, play, publish_snapshot
        is_default = args.profile == Path(".cv-play/demo")
        scoped = args.moving_domain is not None or getattr(args, "moving_appearance", None) is not None
        try:
            if args.command == "freeze-moving-offline":
                if is_default:
                    parser.error("Separate offline learning profile required")
                data = export_snapshot(args.profile, moving_domain=args.moving_domain) if scoped else export_snapshot(args.profile)
                publish_snapshot(args.output, data)
                extra = dict(moving_domain=args.moving_domain, coverage=json.loads(data)["coverage"]) if scoped else {}
                print(json.dumps(dict(sha256=sha256(data).hexdigest(), bytes=len(data), approval=False, **extra)))
            else:
                if not is_default:
                    parser.error("Frozen Play takes a pinned snapshot, not a profile")
                extra = dict(moving_domain=args.moving_domain, moving_appearance=args.moving_appearance) if scoped else {}
                report = play(args.snapshot, args.expected_sha256, authorize=args.authorize, seed=args.seed, **extra)
                print(json.dumps(report, indent=2))
        except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
            parser.error("Invalid Moving appearance ledger database" if scoped and isinstance(exc, sqlite3.Error) else str(exc))
        return
    game = getattr(args, "game", None)
    default_profile = args.profile.resolve() == Path(".cv-play/demo").resolve()
    if game and game != "stages" and default_profile:
        parser.error("Specify a separate --profile before using this game")
    if args.command in ("strategy-train","strategy-evaluate"):
        from .adaptive_strategy import train_strategy,evaluate_strategy
        if default_profile:
            parser.error("Specify a separate profile for strategy evaluation")
        try:
            report=(train_strategy(args.profile,library=args.library) if args.command=="strategy-train"
                    else evaluate_strategy(args.profile,args.id))
        except (ValueError,RuntimeError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command in ("skill-refine-train","skill-refine-evaluate"):
        from .skill_refinement import train_refinement,evaluate_refinement
        if default_profile:
            parser.error("Specify a separate profile for skill refinement")
        try:
            if args.command=="skill-refine-train":
                from .model_config import MODEL_OPTIONS
                if any(getattr(args,k,None) is not None for k in MODEL_OPTIONS) and not args.authorize_model:
                    parser.error("Model options require explicit authorization")
                if bool(args.endpoint or args.model)!=args.authorize_model:
                    parser.error("Endpoint/model and explicit authorization must be paired")
                model=None
                if args.authorize_model:
                    from .skill_refinement import _limits
                    _limits(args.rounds,args.steps)
                    model=configured_model(None,args,max_calls=args.rounds*8*args.steps)
                report=train_refinement(args.profile,rounds=args.rounds,max_steps=args.steps,
                                        model=model,authorize_model=args.authorize_model)
            else:
                report=evaluate_refinement(args.profile,args.id)
        except (ValueError,RuntimeError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command=="iterative-train":
        if default_profile:
            parser.error("Specify a separate new profile for iterative learning")
        try:
            from .iterative_learning import train_iterative
            report=train_iterative(args.profile,rounds=args.rounds,episodes=args.episodes,
                                   updates=args.updates,workers=args.workers,seed=args.seed)
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] for iterative learning")
            raise
        except (ValueError,RuntimeError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command in ("learning-create","learning-advance","learning-status"):
        from .learning_run import LearningRun, LearningSpec
        if default_profile:
            parser.error("Specify a separate profile for a learning run")
        try:
            if args.command=="learning-create":
                report=LearningRun.create(args.profile,LearningSpec(args.algorithm,args.episodes,args.seed,args.device)).status()
            elif args.command=="learning-advance":
                report=LearningRun(args.profile).advance(holdout=args.holdout)
            else:
                report=LearningRun(args.profile).status()
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] for neural learning")
            raise
        except (ValueError,RuntimeError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command == "evaluate-live-offline":
        from .live_learning_evaluation import evaluate
        if default_profile:
            parser.error("Separate offline learning profile required")
        try:
            report=evaluate(Profile(args.profile),args.game,authorize=args.authorize,episodes=args.episodes,steps=args.steps,variant=args.variant)
        except (ValueError,RuntimeError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command == "learn-live-offline":
        import sqlite3
        from .live_learning_run import run
        if default_profile:
            parser.error("Separate offline learning profile required")
        scoped = args.moving_domain is not None or args.moving_appearance is not None
        try:
            extra = {}
            if scoped:
                from .moving_appearance_scope import selection
                selection(args.moving_domain, args.moving_appearance)
                if args.game != "moving" or args.variant != "mixed-v2":
                    parser.error("Appearance learning is restricted to the owned Moving mixed CLI")
                extra = dict(moving_domain=args.moving_domain, moving_appearance=args.moving_appearance)
            report=run(Profile(args.profile),args.game,authorize=args.authorize,authorize_learning=args.authorize_learning,
                       seconds=args.seconds,episodes=args.episodes,actions=args.max_actions,variant=args.variant,**extra)
        except sqlite3.Error:
            if not scoped:
                raise
            parser.error("Invalid Moving appearance ledger database")
        except (ValueError,RuntimeError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command == "visual-explore-live":
        from .actions import ActionCapabilities
        from .native_hybrid import run_native_hybrid,supported
        from .visual_exploration import VisualExplorer
        from .capture_region import parse_region
        from .native_backend import get_native_backend
        from .windows import window_identity
        backend=get_native_backend(args.backend)
        identify=window_identity if args.backend=="windows" else backend.identity
        if default_profile or not (supported() if args.backend=="windows" else backend.supported()):
            parser.error("Separate profile and selected native backend required")
        try:
            if not 1<=args.seconds<=30 or not 1<=args.max_actions<=32 or args.hwnd<=0:
                raise ValueError("Invalid supervised exploration limits")
            caps=ActionCapabilities(tuple(k.strip().lower() for k in args.keys.split(",") if k.strip()),
                                    ("hold",) if args.allow_holds else ())
            if not 1<=args.stagnation_limit<=32 or not 0<=args.settle_ms<=1000:
                raise ValueError("Invalid adaptive exploration settings")
            if not caps.keys or "f12" in caps.keys:
                raise ValueError("Explicit key allowlist required; F12 is reserved")
            region=parse_region(args.capture_region)
            identity=identify(args.hwnd)
            profile=Profile(args.profile)
            profile.check_environment(args.backend)
            print("Focus the authorized offline game window now. Exploratory key taps and explicitly authorized holds may be sent; F12 stops input.",flush=True)
            time.sleep(5)
            if identify(args.hwnd)!=identity:
                raise ValueError("Authorized window identity changed")
            report=run_native_hybrid(profile,args.hwnd,caps,(),goal="Explore visible changes",
                    authorize=args.authorize,seconds=args.seconds,max_actions=args.max_actions,
                    max_requests=0,expected_identity=identity,local_policy=VisualExplorer(caps,adaptive=True,
                        stagnation_limit=args.stagnation_limit),settle_ms=args.settle_ms,capture_region=region,remember_controls=args.remember_controls,environment=args.backend,
                    **({"record_host_call_timing": True} if args.record_host_call_timing else {}))
        except (ValueError,RuntimeError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command == "hybrid-live":
        from .actions import ActionCapabilities
        from .native_hybrid import run_native_hybrid, supported
        from .capture_region import parse_region
        from .reactive import load_catalog
        from .objectives import VisualObjective
        from .native_backend import get_native_backend
        backend=get_native_backend(args.backend)
        if default_profile or not (supported() if args.backend=="windows" else backend.supported()):
            parser.error("Separate profile and selected native backend required")
        from .model_config import MODEL_OPTIONS
        if (args.endpoint or args.model or any(getattr(args,k,None) is not None for k in MODEL_OPTIONS)) and not args.authorize_model:
            parser.error("--authorize-model is required for external requests")
        try:
            caps = ActionCapabilities(tuple(k.strip().lower() for k in args.keys.split(",") if k.strip()),
                                      tuple(k.strip() for k in args.actions.split(",") if k.strip()),
                                      tuple(k.strip() for k in args.buttons.split(",") if k.strip()))
            profile = Profile(args.profile)
            profile.check_environment(args.backend)
            identity=backend.identity(args.hwnd) if args.backend!="windows" else None
            region=parse_region(args.capture_region)
            if region is not None and (args.skills or args.objective or not args.authorize_model):
                raise ValueError("Capture region requires model-only play without a catalog or objective")
            skills = load_catalog(args.skills) if args.skills else () if region is not None else profile.champion()[1]
            objective = VisualObjective.load(args.objective) if args.objective else None
            model = None
            if args.authorize_model:
                # A real-time result cannot use the long synchronous gateway defaults.
                args.timeout, args.deadline, args.retries = .75, .9, 0
                model = configured_model(profile,args,max_calls=args.max_requests)
            print("Focus the authorized offline game window now. F12 stops input.",flush=True)
            time.sleep(5)
            if identity is not None and backend.identity(args.hwnd)!=identity:
                raise ValueError("Authorized window identity changed")
            report = run_native_hybrid(profile,args.hwnd,caps,skills,goal=args.goal,
                authorize=args.authorize,model=model,authorize_model=args.authorize_model,
                objective=objective,seconds=args.seconds,interval_ms=args.interval_ms,
                max_age_ms=args.max_age_ms,max_actions=args.max_actions,
                max_requests=args.max_requests,watchdog_ms=args.watchdog_ms,capture_region=region,
                expected_identity=identity,environment=args.backend)
        except (ValueError,RuntimeError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command == "watchdog-demo":
        from .watchdog import watchdog_demo
        try:
            report = watchdog_demo(timeout_ms=args.timeout_ms)
        except (ValueError, RuntimeError, OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2))
        return
    if args.command == "capture-demo":
        from .capture_stream import capture_demo
        try:
            report = capture_demo(interval_ms=args.interval_ms, max_frames=args.frames,
                                  seconds=args.seconds, consumer_ms=args.consumer_ms)
        except (ValueError, RuntimeError, OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2))
        return
    if args.command in ("extended-reference-train","extended-reference-evaluate"):
        if default_profile:
            parser.error("Specify a separate --profile for extended reference evaluation")
        try:
            from .extended_reference import train,evaluate
            report=(train(args.profile,games=args.games,episodes=args.episodes,steps=args.steps,
                          repetitions=args.repetitions,evaluation_episodes=args.evaluation_episodes,
                          memory_mib=args.memory_mib) if args.command=="extended-reference-train"
                    else evaluate(args.profile,args.id,authorize=args.authorize,memory_mib=args.memory_mib))
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] for extended reference evaluation")
            raise
        except (ValueError,OSError,RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command in ("strategic-learning-train","strategic-learning-evaluate"):
        if default_profile:
            parser.error("Specify a separate --profile for strategic learning")
        try:
            from .strategic_learning import train,evaluate
            report=(train(args.profile,game=args.game,episodes=args.episodes,steps=args.steps,
                          updates=args.updates,seed=args.seed) if args.command=="strategic-learning-train"
                    else evaluate(args.profile,args.id,authorize=args.authorize))
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] for strategic learning")
            raise
        except (ValueError,OSError,RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command in ("palette-learning-train","palette-learning-evaluate"):
        if default_profile:
            parser.error("Specify a separate --profile for palette learning")
        try:
            from .palette_learning import train,evaluate
            report=(train(args.profile,game=args.game,episodes=args.episodes,steps=args.steps,
                          updates=args.updates,seeds=args.seeds) if args.command=="palette-learning-train"
                    else evaluate(args.profile,args.id,authorize=args.authorize))
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] for palette learning")
            raise
        except (ValueError,OSError,RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command in ("dueling-validation-train","dueling-validation-evaluate"):
        if default_profile:
            parser.error("Specify a separate --profile for dueling validation")
        try:
            from .dueling_validation import train,evaluate
            report=(train(args.profile,games=args.games,episodes=args.episodes,steps=args.steps,
                          updates=args.updates,seeds=args.seeds) if args.command=="dueling-validation-train"
                    else evaluate(args.profile,args.id,authorize=args.authorize))
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] for dueling validation")
            raise
        except (ValueError,OSError,RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command.startswith("research-"):
        if default_profile:
            parser.error("Specify a separate --profile for research")
        try:
            from .research_run import ResearchRun
            run=ResearchRun(args.profile)
            if args.command=="research-create":
                report=ResearchRun.create(args.profile,game=args.game,algorithm=args.algorithm,
                    checkpoints=args.checkpoints,steps=args.steps,updates=args.updates,
                    repetitions=args.repetitions,evaluation_episodes=args.evaluation_episodes,seed=args.seed).status()
            elif args.command=="research-advance":
                if args.holdout and args.all:
                    parser.error("Holdout and all remaining training are separate phases")
                report=run.advance(holdout=args.holdout,memory_mib=args.memory_mib)
                while args.all and report["state"]=="created":
                    report=run.advance(memory_mib=args.memory_mib)
            elif args.command=="research-recover":
                report=run.recover()
            else:
                report=run.status()
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] for research")
            raise
        except (ValueError,OSError,RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command.startswith("active-run-"):
        if default_profile:
            parser.error("Specify a separate --profile for durable active training")
        try:
            from .active_run import ActiveRun
            run=ActiveRun(args.profile)
            if args.command=="active-run-create":
                report=ActiveRun.create(args.profile,games=args.games,horizons=args.horizons,
                    episodes=args.episodes,updates=args.updates,seed=args.seed).status()
            elif args.command=="active-run-advance":
                report=run.advance(holdout=args.holdout,memory_mib=args.memory_mib)
            elif args.command=="active-run-recover":
                report=run.recover()
            else:
                report=run.status()
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] for active training")
            raise
        except (ValueError,OSError,RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command=="active-transfer-evaluate":
        if default_profile:
            parser.error("Specify the existing active learning --profile")
        try:
            from .transfer_probe import evaluate
            report=evaluate(args.profile,args.id,source=args.source,target=args.target,authorize=args.authorize)
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] for active transfer")
            raise
        except (ValueError,OSError,RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command in ("active-learning-train","active-learning-evaluate"):
        if default_profile:
            parser.error("Specify a separate --profile for active learning")
        try:
            from .active_experiment import train,evaluate
            report=(train(args.profile,games=args.games,horizons=args.horizons,
                          episodes=args.episodes,updates=args.updates,seed=args.seed)
                    if args.command=="active-learning-train" else evaluate(args.profile,args.id))
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] for active learning")
            raise
        except (ValueError,OSError,RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command in ("longitudinal-train","longitudinal-evaluate"):
        if default_profile:
            parser.error("Specify a separate --profile for longitudinal experiments")
        try:
            from .longitudinal import train,evaluate
            report=(train(args.profile,games=args.games,horizons=args.horizons,
                          episodes=args.episodes,updates=args.updates,seed=args.seed)
                    if args.command=="longitudinal-train" else evaluate(args.profile,args.id))
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] for longitudinal experiments")
            raise
        except (ValueError,OSError,RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command=="continuous-offline":
        from .continuous_play import run,validate_limits
        from .knowledge_library import environments
        if default_profile:
            parser.error("Specify a separate --profile for continuous supervision")
        try:
            validate_limits(args.seconds,args.episodes,args.actions)
            if args.game not in environments():
                raise ValueError("Continuous supervision requires a registered offline game")
            report=run(Profile(args.profile),args.game,authorize=args.authorize,
                       seconds=args.seconds,episodes=args.episodes,actions=args.actions)
        except (ValueError,OSError,RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command.startswith("continual-dqn-"):
        if default_profile:
            parser.error("Specify a separate --profile for continual training")
        try:
            from .continual_dqn import ContinualDQN
            run=ContinualDQN(args.profile)
            if args.command=="continual-dqn-create":
                report=ContinualDQN.create(args.profile,args.source,args.sessions,
                                           updates=args.updates,seed=args.seed).status()
            elif args.command=="continual-dqn-append":
                report=run.append(args.source,args.sessions,updates=args.updates)
            elif args.command=="continual-dqn-advance":
                report=run.advance(args.source,updates=args.updates)
            elif args.command=="continual-dqn-export":
                report=run.export(args.source,args.destination)
            else:
                report=run.status()
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] for continual DQN")
            raise
        except (ValueError,OSError,RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command in ("visual-subgoal-fit","visual-subgoal-evaluate"):
        from .subgoal_mining import fit,evaluate
        if default_profile:
            parser.error("Specify a separate --profile for subgoal artifacts")
        try:
            report=(fit(args.training,args.development,args.profile) if args.command=="visual-subgoal-fit"
                    else evaluate(args.training,args.development,args.profile,args.id,authorize=args.authorize))
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command=="success-corpus":
        from .success_corpus import load
        if default_profile:
            parser.error("Specify the existing source --profile for native corpus")
        try:
            scope,corpus=load(args.profile,args.sessions)
            report=dict(corpus.summary(),scope=scope)
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command=="experience-diagnostics":
        from .experience_diagnostics import inspect
        if default_profile:
            parser.error("Specify the existing source --profile for native diagnostics")
        try:
            report=inspect(args.profile,args.sessions)
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command.startswith("visual-memory-"):
        from .semantic_memory import VisualMemory,query_file
        if default_profile:
            parser.error("Specify a separate --profile for visual memory")
        try:
            memory=VisualMemory(args.profile)
            if args.command=="visual-memory-ingest":
                report=memory.ingest(args.source,args.session)
            elif args.command=="visual-memory-status":
                report=memory.status()
            else:
                report=query_file(args.profile,args.frame,representation=args.representation,limit=args.limit)
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command in ("learning-search-train","learning-search-evaluate"):
        if default_profile:
            parser.error("Specify a separate --profile for learning search")
        try:
            from .learning_search import train,evaluate
            report=(train(args.profile,games=args.games,episodes=args.episodes,steps=args.steps,
                          repetitions=args.repetitions,neural=args.neural,external=args.external,
                          authorize_external=args.authorize_external)
                    if args.command=="learning-search-train" else
                    evaluate(args.profile,args.id,authorize_external=args.authorize_external))
        except (ValueError,RuntimeError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command=="accelerated-dqn-train":
        if default_profile:
            parser.error("Specify a separate --profile for accelerated training")
        try:
            from .accelerated_dqn import train
            report=train(args.profile,episodes=args.episodes,workers=args.workers,
                         batch_size=args.batch_size,seed=args.seed,device=args.device,
                         precision=args.precision,gpu_mib=args.gpu_mib)
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] for accelerated training")
            raise
        except (ValueError,RuntimeError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command in ("tuning-train","tuning-evaluate"):
        if default_profile:
            parser.error("Specify a separate --profile for tuning")
        try:
            from .tuning import train_tuning,evaluate_tuning
            report=(train_tuning(args.profile,workers=args.workers,seed=args.seed,device=args.device)
                    if args.command=="tuning-train" else evaluate_tuning(args.profile,args.id,device=args.device))
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] for neural tuning")
            raise
        except (ValueError,OSError,RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command in ("batch-collect","batch-benchmark"):
        from .batched_inference import collect_batched,benchmark_batched
        if args.command=="batch-collect" and default_profile:
            parser.error("Specify a separate new --profile for batch collection")
        try:
            options=dict(workers=args.workers,episodes=args.episodes,batch_size=args.batch_size,device=args.device)
            report=(collect_batched(args.profile,args.source,args.checkpoint,**options) if args.command=="batch-collect"
                    else benchmark_batched(args.source,args.checkpoint,**options))
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] for batched inference")
            raise
        except (ValueError,OSError,RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command in ("parallel-collect","parallel-benchmark"):
        from .parallel import collect_parallel,benchmark_parallel
        if args.command=="parallel-collect" and default_profile:
            parser.error("Specify a new separate --profile for parallel collection")
        try:
            options=dict(workers=args.workers,episodes=args.episodes,seed=args.seed)
            report=collect_parallel(args.profile,**options) if args.command=="parallel-collect" else benchmark_parallel(**options)
        except (ValueError,OSError,RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command in ("transfer-train","transfer-evaluate"):
        from .transfer import train_transfer,evaluate_transfer
        if default_profile:
            parser.error("Specify a separate --profile for transfer")
        try:
            report=(train_transfer(args.profile,args.library) if args.command=="transfer-train"
                    else evaluate_transfer(args.profile,args.id))
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command.startswith("knowledge-"):
        from .knowledge_library import KnowledgeLibrary,export_champion
        from .core import Observation,MAX_FRAME_BYTES
        from PIL import Image
        from io import BytesIO
        try:
            if args.command=="knowledge-export":
                report=export_champion(args.profile,args.library,game,args.version)
            elif args.command=="knowledge-list":
                report=KnowledgeLibrary(args.library).entries(game=args.source_game)
            else:
                with args.screenshot.open("rb") as f:
                    data=f.read(MAX_FRAME_BYTES+1)
                if len(data)>MAX_FRAME_BYTES:
                    raise ValueError("Knowledge screenshot exceeds byte limit")
                with Image.open(BytesIO(data)) as im:
                    if im.format!="PNG" or im.mode!="RGB" or not 1<=im.width<=1280 or not 1<=im.height<=960:
                        raise ValueError("Expected bounded RGB PNG")
                    im.load()
                report=KnowledgeLibrary(args.library).search(Observation(data,0),args.target_game)
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command in ("reactive-demo", "reactive-live"):
        import sys
        from .actions import ActionCapabilities
        from .integration import stop_requested
        from .reactive import run_reactive, load_catalog, limits, freeze, MAX_TICKS
        from .realtime_game import RealtimeHurdles
        if default_profile:
            parser.error("Specify a separate --profile before using reactive gameplay")
        try:
            limits(args.seconds, args.interval_ms, args.max_age_ms, args.max_actions, MAX_TICKS)
            skills = load_catalog(args.skills)
            if args.stop_file is not None and (not args.stop_file.is_absolute() or stop_requested(args.stop_file)):
                parser.error("Stop sentinel must be an absent absolute path in an existing private directory")
            if args.command == "reactive-live":
                if sys.platform != "win32" or args.hwnd <= 0:
                    parser.error("Native Windows Python and a positive window handle are required")
                keys = tuple(k.strip().lower() for k in args.keys.split(",") if k.strip())
                extended = tuple(k.strip() for k in args.actions.split(",") if k.strip())
                buttons = tuple(k.strip() for k in args.buttons.split(",") if k.strip())
                caps = ActionCapabilities(keys,extended,buttons)
                scope = "windows"
            else:
                if not 0 <= args.seed <= 10**9:
                    parser.error("Invalid reference seed")
                caps = RealtimeHurdles.action_capabilities
                scope = "reactive-hurdles"
            skills = freeze(skills,caps)
        except (OSError,ValueError) as exc:
            parser.error(str(exc))
        profile = Profile(args.profile)
        profile.check_environment(scope)
        if args.command == "reactive-live":
            from .windows import WindowsGame
            print("Focus the authorized offline game window now. F12 stops input.", flush=True)
            time.sleep(5)
            if stop_requested(args.stop_file):
                parser.error("External stop requested")
            env = WindowsGame(args.hwnd,keys,extended=extended,buttons=buttons,stop_file=args.stop_file)
        else:
            env = RealtimeHurdles()
            env.reset(args.seed)
        try:
            profile.bind_environment(scope)
        except BaseException:
            env.close()
            raise
        report = run_reactive(env,profile,skills,seconds=args.seconds,
                              interval_ms=args.interval_ms,max_age_ms=args.max_age_ms,
                              max_actions=args.max_actions,expected_capabilities=caps,
                              cancelled=lambda: stop_requested(args.stop_file))
        print(json.dumps(report,indent=2))
        return
    if args.command == "perceive":
        from .sandbox import load_frame
        from .perception import LocalPerception, similarity
        if bool(args.endpoint) != bool(args.model):
            parser.error("--endpoint and --model must be supplied together")
        if bool(args.endpoint) != args.authorize:
            parser.error("Remote perception requires an explicit endpoint, model and --authorize")
        detector = LocalPerception()
        if args.endpoint:
            detector = configured_model(None,args,max_calls=6)
        frames = [load_frame(args.frame)]
        if args.compare:
            frames.append(load_frame(args.compare))
        scenes = [detector.perceive(frame) for frame in frames]
        result = dict(scene=scenes[0].describe())
        if len(scenes) == 2:
            result.update(comparison=scenes[1].describe(),
                          similarity=similarity(*scenes, ignore_color=args.ignore_color))
        print(json.dumps(result, indent=2))
        return
    if args.command in ("planning-train","planning-evaluate"):
        from .dynamic_planning import train_planner,evaluate_planner
        if default_profile:
            parser.error("Specify the existing world --profile")
        try:
            result = (train_planner(args.profile,args.id) if args.command=="planning-train"
                      else evaluate_planner(args.profile,args.id))
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(result,indent=2))
        return
    if args.command in ("simulator-generate","simulator-evaluate"):
        from .generated_simulator import generate_simulator,evaluate_simulator
        if default_profile:
            parser.error("Specify the existing world --profile")
        try:
            result = (generate_simulator(args.profile,args.id) if args.command=="simulator-generate"
                      else evaluate_simulator(args.profile,args.id))
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(result,indent=2))
        return
    if args.command in ("world-train","world-evaluate"):
        from .world_model import train_world,evaluate_world
        if default_profile:
            parser.error("Specify a separate --profile for world learning")
        try:
            result = (train_world(args.profile) if args.command=="world-train" else evaluate_world(args.profile,args.id))
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(result,indent=2))
        return
    if args.command in ("external-compare-train","external-compare-evaluate"):
        from .external_comparison import train_comparison,evaluate_comparison
        if default_profile:
            parser.error("Specify an explicit external comparison artifact profile")
        try:
            report=(train_comparison(args.profile,args.game,episodes=args.episodes,steps=args.steps,authorize=args.authorize)
                    if args.command=="external-compare-train" else evaluate_comparison(args.profile,args.id,authorize=args.authorize))
        except (ValueError,OSError,RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command in ("operator-demo-record","operator-imitation-fit","operator-imitation-validate"):
        from .operator_demonstrations import console_record,fit,validate,load_manifest
        if default_profile:
            parser.error("Specify an explicit demonstration or artifact profile")
        try:
            if args.command=="operator-demo-record":
                report=console_record(Profile(args.profile),args.game,split=args.split,
                                      seed=args.seed,steps=args.steps,authorize=args.authorize)
            elif args.command=="operator-imitation-fit":
                report=fit(args.recordings,args.profile,load_manifest(args.train,"train"),
                           load_manifest(args.development,"development"))
            else:
                report=validate(args.recordings,args.profile,args.id,args.holdout)
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command.startswith("visual-lifecycle-"):
        from .visual_lifecycle import fit,validate,load_manifest
        if default_profile:
            parser.error("Specify an explicit --profile for visual lifecycle")
        try:
            if args.command=="visual-lifecycle-fit":
                report=fit(args.recordings,args.profile,load_manifest(args.train),load_manifest(args.development))
            else:
                report=validate(args.recordings,args.profile,args.id,args.holdout)
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command.startswith("visual-objective-"):
        from .recorded_objectives import scan,fit,validate,load_manifest
        if default_profile:
            parser.error("Specify an explicit --profile for recorded objectives")
        try:
            if args.command=="visual-objective-scan":
                report=scan(args.profile,args.sessions)
            elif args.command=="visual-objective-fit":
                report=fit(args.recordings,args.profile,load_manifest(args.train),load_manifest(args.development))
            else:
                report=validate(args.recordings,args.profile,args.id,args.holdout)
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command in ("objective-discover","objective-evaluate"):
        from .objective_discovery import discover_objectives,evaluate_objectives
        if default_profile:
            parser.error("Specify a separate --profile for objective discovery")
        try:
            result = (discover_objectives(args.profile) if args.command=="objective-discover"
                      else evaluate_objectives(args.profile,args.id))
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(result,indent=2))
        return
    if args.command == "track-session":
        from .tracking import analyze_tracking
        try:
            print(json.dumps(analyze_tracking(args.profile,args.session),indent=2))
        except (OSError,ValueError,KeyError) as exc:
            parser.error(f"Cannot track recording: {exc}")
        return
    if args.command == "discovery-route":
        import sqlite3
        from .discovery_graph import suggest_route
        if default_profile:
            parser.error("Specify the existing --profile for discovery routes")
        try:
            print(json.dumps(suggest_route(args.profile, args.sessions, args.start, args.goal,
                                           max_hops=args.max_hops), indent=2))
        except (OSError, ValueError, sqlite3.Error) as exc:
            parser.error(f"Cannot plan discovery route: {exc}")
        return
    if args.command == "discovery-state-audit":
        import sqlite3
        from .discovery_state_audit import audit_state_index
        if default_profile:
            parser.error("Specify the existing --profile for discovery state audit")
        try:
            if args.check_rebuild_order:
                report = audit_state_index(args.profile, check_rebuild_order=True)
            else:
                report = audit_state_index(args.profile)
            print(json.dumps(report, indent=2))
        except sqlite3.Error:
            parser.error("Cannot audit discovery state index: unreadable or oversized SQLite data")
        except (OSError, ValueError) as exc:
            parser.error(f"Cannot audit discovery state index: {exc}")
        return
    if args.command in ("discovery-state-index", "discovery-state-query"):
        import sqlite3
        from .core import MAX_FRAME_BYTES
        from .discovery_states import index_session, query_image
        if default_profile:
            parser.error("Specify the existing --profile for discovery states")
        try:
            if args.command == "discovery-state-index":
                result = index_session(args.profile, args.session)
            else:
                if not args.png.is_file():
                    raise ValueError("Query PNG must be a regular file")
                with args.png.open("rb") as handle:
                    result = query_image(args.profile, args.session, handle.read(MAX_FRAME_BYTES+1),
                                         context=args.context)
            print(json.dumps(result, indent=2))
        except (OSError, ValueError, sqlite3.Error) as exc:
            parser.error(f"Cannot use discovery state index: {exc}")
        return
    if args.command == "discovery-import":
        import sqlite3
        from .discovery_evidence import import_recording
        if default_profile:
            parser.error("Specify the source --profile for discovery import")
        try:
            print(json.dumps(import_recording(args.profile, args.session, args.game), indent=2))
        except (OSError, ValueError, sqlite3.Error) as exc:
            parser.error(f"Cannot import recording: {exc}")
        return
    if args.command == "temporal-analyze":
        from .temporal import analyze_temporal
        try:
            print(json.dumps(analyze_temporal(args.profile, args.session), indent=2))
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f"Cannot analyze recording: {exc}")
        return
    if args.command == "profile-health":
        from .integration import profile_health
        if not 1 <= args.quota_mib <= 1024**2:
            parser.error("Expected quota in MiB between 1 and 1048576")
        try:
            report = profile_health(args.profile, args.quota_mib * 1024**2)
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(f"Cannot inspect profile: {exc}")
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
        return
    if args.command == "integration-validate":
        import sys
        from .validation import validate_integrations, ReadOnlyModelProfile
        if args.model_probe != args.authorize_model:
            parser.error("--model-probe and --authorize-model must be paired")
        from .model_config import MODEL_OPTIONS
        model_options = (args.endpoint,args.model,*(getattr(args,key,None) for key in MODEL_OPTIONS))
        if not args.model_probe and any(option is not None for option in model_options):
            parser.error("Model options require an authorized model probe")
        if bool(args.endpoint) != bool(args.model):
            parser.error("--endpoint and --model must be supplied together")
        def model_factory():
            args.timeout = 30 if args.timeout is None else args.timeout
            args.deadline = 45 if args.deadline is None else args.deadline
            args.retries = 1 if args.retries is None else args.retries
            profile = None if args.endpoint else ReadOnlyModelProfile(args.profile)
            return configured_model(profile, args, max_calls=30)
        def focus_window():
            print("Focus the authorized offline test window now. F12 stops input.", file=sys.stderr, flush=True)
            time.sleep(5)
        try:
            report = validate_integrations(samples=args.samples,
                     model_factory=model_factory if args.model_probe else None,
                     authorize_model=args.authorize_model, hwnd=args.hwnd, key=args.test_key,
                     authorize_window=args.authorize_window, stop_file=args.stop_file,
                     before_native=focus_window)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
        return
    if args.command == "windows-check":
        import sys
        from .core import Action
        from .integration import capture_probe
        if sys.platform != "win32":
            parser.error("Native Windows Python is required")
        if args.hwnd <= 0 or args.test_key == "f12":
            parser.error("Invalid handle or reserved F12 key")
        if args.test_key is not None:
            Action(args.test_key)
        print("Focus the authorized test window now. F12 stops input.", flush=True)
        time.sleep(5)
        print(json.dumps(capture_probe(args.hwnd, args.test_key), indent=2))
        return
    if args.command == "wayland-session-check":
        from .wayland_consent import run
        result=run(authorize=args.authorize,seconds=args.seconds)
        print(json.dumps(result,indent=2))
        return 0 if result["status"]=="negotiated" else 1
    if args.command == "wayland-check":
        from .wayland_readiness import check
        print(json.dumps(check(),indent=2))
        return
    if args.command == "native-check":
        from .native_readiness import check
        print(json.dumps(check(),indent=2))
        return
    if args.command == "native-targets":
        from .native_backend import get_native_backend
        backend=get_native_backend(args.backend)
        if not backend.supported():
            parser.error("Selected native backend is unavailable")
        try:
            rows=[dict(title=title,**backend.target_metadata(target,backend.identity(target)))
                  for target,title in backend.list_targets()[:100]]
        except (RuntimeError,ValueError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(rows,indent=2))
        return
    if args.command == "windows":
        from .windows import list_windows
        for hwnd, title in list_windows():
            print(f"{hwnd}\t{title}")
        return
    if args.command == "live":
        if not args.authorize:
            parser.error("--authorize is required for capture, external model requests and input")
        if default_profile:
            parser.error("Specify a separate --profile before the live subcommand")
    if args.command in ("benchmark-v2-train", "benchmark-v2-evaluate"):
        from .benchmark_v2 import train_v2, evaluate_v2
        if default_profile:
            parser.error("Specify a separate --profile for benchmark v2")
        try:
            result = (train_v2(args.profile, max_steps=args.steps) if args.command == "benchmark-v2-train"
                      else evaluate_v2(args.profile, split=args.split, max_steps=args.steps))
        except (ValueError, FileExistsError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2))
        return
    if args.command == "benchmark-train":
        from .benchmarks import train_reserved
        try:
            print(json.dumps(train_reserved(game, args.profile, max_steps=args.steps), indent=2))
        except (ValueError, FileExistsError) as exc:
            parser.error(str(exc))
        return
    if args.command.startswith("selfplay-"):
        if default_profile:
            parser.error("Specify a separate --profile for self-play")
        try:
            from .selfplay import train_selfplay,evaluate_selfplay,SelfplayStore
            from .neural_training import ReadOnlyNeuralProfile
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] to enable self-play")
            raise
        try:
            if args.command=="selfplay-train":
                report=train_selfplay(args.profile,generations=args.generations,matches=args.matches,seed=args.seed,device=args.device)
            elif args.command=="selfplay-evaluate":
                report=evaluate_selfplay(args.profile,split=args.split,device=args.device)
            else:
                report=SelfplayStore(ReadOnlyNeuralProfile(args.profile)).generations()
        except (ValueError,FileExistsError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command.startswith(("demonstration-","imitation-")):
        if default_profile:
            parser.error("Specify a separate --profile for demonstration learning")
        try:
            from .demonstrations import DemonstrationStore,record_demonstration,split_seed
            from .imitation import train_imitation,evaluate_imitation
            from .neural_training import ReadOnlyNeuralProfile
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] to enable demonstration learning")
            raise
        try:
            if args.command=="demonstration-record":
                split_seed(args.split,args.seed)
                if (args.teacher_profile is None)!=(args.teacher_checkpoint is None):
                    raise ValueError("Teacher profile and checkpoint must be supplied together")
                actions=None
                if args.operator_actions is not None:
                    with args.operator_actions.open("rb") as f:
                        raw=f.read(16385)
                    if len(raw)>16384:
                        raise ValueError("Operator sequence file exceeds budget")
                    actions=json.loads(raw)
                    if not isinstance(actions,list):
                        raise ValueError("Expected an operator action list")
                report=record_demonstration(Profile(args.profile),game,split=args.split,seed=args.seed,
                         operator_actions=actions,teacher_root=args.teacher_profile,teacher_checkpoint=args.teacher_checkpoint)
            elif args.command=="demonstration-list":
                report=DemonstrationStore(ReadOnlyNeuralProfile(args.profile),game).records()
            elif args.command=="imitation-train":
                report=train_imitation(Profile(args.profile),game,seed=args.seed,epochs=args.epochs,device=args.device)
            else:
                report=evaluate_imitation(args.profile,game,args.id,split=args.split,device=args.device)
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command.startswith("actor-"):
        if default_profile:
            parser.error("Specify a separate fresh --profile for actor-critic")
        try:
            from .actor_training import train_actor,evaluate_actor
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] to enable actor-critic")
            raise
        try:
            report = (train_actor(args.profile,episodes=args.episodes,seed=args.seed,device=args.device)
                      if args.command=="actor-train" else
                      evaluate_actor(args.profile,args.id,split=args.split,device=args.device))
        except (ValueError,FileExistsError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command.startswith("dqn-"):
        if default_profile:
            parser.error("Specify a separate fresh --profile for DQN")
        try:
            from .dqn import train_dqn,evaluate_dqn
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] to enable DQN")
            raise
        try:
            report = (train_dqn(args.profile,episodes=args.episodes,seed=args.seed,device=args.device)
                      if args.command=="dqn-train" else
                      evaluate_dqn(args.profile,args.id,split=args.split,device=args.device))
        except (ValueError,FileExistsError) as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command.startswith("neural-"):
        try:
            from .neural_training import fit_replay,evaluate_neural,ReadOnlyNeuralProfile
        except ModuleNotFoundError as exc:
            if exc.name=="torch":
                parser.error("Install cv-play[neural] to enable neural learning")
            raise
        try:
            profile = (Profile(args.profile) if args.command=="neural-fit" else ReadOnlyNeuralProfile(args.profile))
            report = (fit_replay(profile,game,seed=args.seed,epochs=args.epochs,batch=args.batch,device=args.device)
                      if args.command=="neural-fit" else
                      evaluate_neural(profile,game,args.id,split=args.split,max_steps=args.steps,device=args.device))
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(report,indent=2))
        return
    if args.command == "checkpoint-compare":
        import sqlite3
        from .checkpoint_comparison import compare_checkpoints
        try:
            print(json.dumps(compare_checkpoints(args.profile, game, args.incumbent, args.challenger,
                                                 split=args.split, steps=args.steps), indent=2))
        except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, RuntimeError, OverflowError):
            parser.error("Cannot compare frozen checkpoints: invalid scope, budget, or offline evidence")
        return
    if args.command == "checkpoint-list" and args.audit:
        import sqlite3
        from .checkpoints import audit_checkpoint_history
        try:
            print(json.dumps(audit_checkpoint_history(args.profile, game), indent=2))
        except (OSError, sqlite3.Error, ValueError, TypeError, RecursionError, OverflowError):
            parser.error("Cannot audit checkpoint history: profile or registry is invalid or unreadable")
        return
    profile = Profile(args.profile)
    if game:
        profile.check_environment(game)
    if args.command.startswith("replay-"):
        from .replay import ReplayStore
        store = ReplayStore(profile)
        if args.command == "replay-import":
            report = dict(imported=store.ingest(args.session), **store.status())
        elif args.command == "replay-sample":
            report = [row.describe() for row in store.sample(args.count, args.seed)]
        else:
            report = store.status()
        print(json.dumps(report, indent=2))
    elif args.command == "model-register":
        print(json.dumps(register_model(profile, args), indent=2))
    elif args.command == "model-show":
        print(json.dumps(profile.setting("model_config"), indent=2))
    elif args.command == "model-clear":
        profile.set_setting("model_config", None)
    elif args.command == "model-check":
        result = configured_model(profile, args, max_calls=18).check()
        print(json.dumps(result, indent=2))
        if not result["vision_probe_passed"]:
            raise SystemExit(1)
    elif args.command == "external-report":
        from .external_games import external_report
        print(json.dumps(external_report(profile,args.id),indent=2))
    elif args.command in ("external-train", "external-evaluate"):
        from .external_games import train_external, evaluate_external
        if args.command == "external-train":
            report = train_external(profile,game,episodes=args.episodes,max_steps=args.steps,authorize=args.authorize)
        else:
            report = evaluate_external(profile,game,split=args.split,max_steps=args.steps,authorize=args.authorize)
        print(json.dumps(report,indent=2))
    elif args.command.startswith("checkpoint-"):
        from .checkpoints import CheckpointStore
        store = CheckpointStore(profile, game)
        if args.command == "checkpoint-save":
            report = dict(id=store.save())
        elif args.command == "checkpoint-select":
            report = store.select(args.id, expected_generation=args.expected_generation, confirm=args.confirm)
        else:
            report = store.list()
        print(json.dumps(report, indent=2))
    elif args.command in ("credit-train", "credit-evaluate"):
        from .credit import train_credit, evaluate_credit
        if args.command == "credit-train":
            report = train_credit(profile, game, episodes=args.episodes, max_steps=args.steps)
        else:
            report = evaluate_credit(profile, game, split=args.split, max_steps=args.steps, checkpoint=args.checkpoint)
        print(json.dumps(report, indent=2))
    elif args.command == "benchmark-suite":
        from .benchmarks import evaluate_frozen
        version, skills = profile.champion()
        report = evaluate_frozen(game, skills, split=args.split, max_steps=args.steps)
        print(json.dumps(dict(report, champion_version=version), indent=2))
    elif args.command == "versions":
        print(json.dumps(profile.versions(), indent=2))
    elif args.command == "rollback":
        print(profile.rollback(args.version, expected_version=profile.champion()[0]))
    elif args.command.startswith("tool"):
        from .sandbox import DockerSandbox, MAX_SOURCE, checked_keys, load_frame
        from .tools import ApprovedTool, ToolRegistry, load_fixtures
        from .action_tools import (ACTION_CONTRACT, KEY_CONTRACT, ActionSandbox, ApprovedActionTool,
                                   load_action_fixtures, parse_scope, read_json)
        from .actions import action_dict
        registry = ToolRegistry(profile)
        if args.command in ("tool-refine", "tool-benchmark", "tool-workflows", "tool-workflow"):
            from .tool_workflow import WorkflowStore, benchmark_tool, refine_tool
            if args.command == "tool-refine":
                if not 1 <= args.max_repairs <= 5:
                    parser.error("Expected 1–5 logical repair requests")
                extended = registry.contract(args.id) == ACTION_CONTRACT
                if extended != bool(args.capabilities):
                    parser.error("Action-v2 refinement requires --capabilities; key-v1 does not accept it")
                caps = parse_scope(read_json(args.capabilities)) if extended else None
                if extended:
                    development, holdout = (load_action_fixtures(path, caps) for path in (args.development, args.holdout))
                else:
                    development, holdout = load_fixtures(args.development), load_fixtures(args.holdout)
                model = configured_model(profile, args, max_calls=args.max_repairs * 6)
                runtime = ActionSandbox(args.image) if extended else DockerSandbox(args.image)
                result = refine_tool(registry, runtime, model, args.id, args.name,
                                     development, holdout, args.goal, max_repairs=args.max_repairs, capabilities=caps)
            elif args.command == "tool-benchmark":
                if not 1 <= args.steps <= 30:
                    parser.error("Invalid benchmark step limit")
                caps = getattr(games[game][0], "action_capabilities", None)
                registry.approval(args.id, args.image, caps)
                runtime = ActionSandbox(args.image) if caps else DockerSandbox(args.image)
                result = benchmark_tool(registry, runtime, args.id, game, games[game][0],
                                        games[game][1], max_steps=args.steps, capabilities=caps)
            elif args.command == "tool-workflow":
                result = WorkflowStore(registry).get(args.id)
            else:
                result = WorkflowStore(registry).list()
            print(json.dumps(result, indent=2))
            if args.command == "tool-refine" and result["state"] != "complete":
                raise SystemExit(1)
        elif args.command == "tool-stage":
            with args.source.open("rb") as fp:
                data = fp.read(MAX_SOURCE + 1)
            if len(data) > MAX_SOURCE:
                parser.error("Tool source exceeds size limit")
            print(registry.stage(args.name, data.decode("utf-8"), contract=args.contract))
        elif args.command == "tool-generate":
            model = configured_model(profile, args, max_calls=6)
            frame = load_frame(args.frame)
            if args.capabilities:
                caps = parse_scope(read_json(args.capabilities))
                source = model.generate_action_tool(frame, caps, profile.history(), args.goal)
                contract = ACTION_CONTRACT
            else:
                source = model.generate_tool(frame, checked_keys(tuple(args.keys.split(","))), profile.history(), args.goal)
                contract = KEY_CONTRACT
            print(registry.stage(args.name, source, contract=contract))
        elif args.command == "tools":
            print(json.dumps(registry.list(), indent=2))
        elif args.command == "tool-inspect":
            print(json.dumps(dict(source=registry.get(args.id), contract=registry.contract(args.id), validations=registry.reports(args.id)), indent=2))
        elif args.command == "tool-validate":
            extended = registry.contract(args.id) == ACTION_CONTRACT
            if extended != bool(args.capabilities):
                parser.error("Action-v2 validation requires --capabilities; key-v1 does not accept it")
            if extended:
                caps = parse_scope(read_json(args.capabilities))
                report = registry.validate(args.id, load_action_fixtures(args.fixtures, caps), ActionSandbox(args.image), capabilities=caps)
            else:
                fixtures = load_fixtures(args.fixtures)
                report = registry.validate(args.id, fixtures, DockerSandbox(args.image))
            print(json.dumps(report, indent=2))
            if not report["passed"]:
                raise SystemExit(1)
        elif args.command == "tool-approve":
            registry.approve(args.id, args.validation)
        elif args.command == "tool-revoke":
            registry.revoke(args.id)
        elif args.command == "tool-play-demo":
            if not 1 <= args.steps <= 30:
                parser.error("Invalid tool episode step limit")
            caps = getattr(games[game][0], "action_capabilities", None)
            registry.approval(args.id, args.image, caps)
            tool = (ApprovedActionTool(registry, args.id, ActionSandbox(args.image), caps) if caps else
                    ApprovedTool(registry, args.id, DockerSandbox(args.image)))
            profile.bind_environment(game)
            env = games[game][0]()
            try:
                env.reset(args.seed)
            except BaseException:
                env.close()
                raise
            print(json.dumps(asdict(run_episode(env, profile, None, games[game][1], tool=tool,
                                                  max_steps=args.steps, max_age=120, mode="tool-play"))))
        else:
            if args.capabilities:
                caps = parse_scope(read_json(args.capabilities))
                registry.approval(args.id, args.image, caps)
                tool = ApprovedActionTool(registry, args.id, ActionSandbox(args.image), caps)
                action = tool.propose_action(load_frame(args.frame), caps)
                print(json.dumps(dict(action=action_dict(action) if action else None)))
            else:
                registry.approved_source(args.id, args.image)
                tool = ApprovedTool(registry, args.id, DockerSandbox(args.image))
                action = tool.propose(load_frame(args.frame), checked_keys(tuple(args.keys.split(","))))
                print(json.dumps(dict(key=action.key if action else None)))
    elif args.command.startswith("reward-"):
        from .rewards import RewardStore
        store = RewardStore(profile)
        if args.command == "reward-discover":
            result = store.discover(args.development, args.holdout)
        elif args.command == "reward-list":
            result = store.list()
        elif args.command == "reward-show":
            result = store.get(args.id)
        else:
            result = store.predict(args.id, args.before, args.after)
        print(json.dumps(result, indent=2))
    elif args.command.startswith("policy-"):
        from .policies import PolicyStore
        from .plans import Plan
        from .hierarchy import Hierarchy
        from .actions import capabilities_for
        from .sandbox import DockerSandbox
        from .action_tools import ActionSandbox
        store = PolicyStore(profile)
        if args.command == "policy-list":
            print(json.dumps(store.list(), indent=2))
        elif args.command == "policy-reset":
            print(json.dumps(store.reset(game, games[game][0]), indent=2))
        else:
            caps = capabilities_for(games[game][0])
            runtime = ((ActionSandbox(args.image) if caps.extended else DockerSandbox(args.image))
                       if args.image else None)
            if args.command == "policy-select":
                from .policies import MAX_CANDIDATES
                if len(args.tool) + len(args.plan) + len(args.hierarchy) >= MAX_CANDIDATES:
                    raise ValueError("Too many policy candidates")
                print(json.dumps(store.select(game, games[game][0], games[game][1], runtime=runtime,
                                              tool_ids=args.tool, plans=[Plan.load(p) for p in args.plan] +
                                              [Hierarchy.load(p) for p in args.hierarchy],
                                              max_steps=args.steps), indent=2))
            else:
                print(json.dumps(asdict(store.play(game, games[game][0], games[game][1], runtime=runtime,
                                                    seed=args.seed, max_steps=args.steps))))
    elif args.command == "recovery-play":
        from .hierarchy import Hierarchy
        from .recovery import run_recovery, benchmark_recovery
        factory, goal = games[game]
        plan = Hierarchy.load(args.plan)
        if args.benchmark:
            result = benchmark_recovery(profile, game, factory, goal, plan,
                                        max_steps=args.steps, max_recoveries=args.recoveries)
        else:
            result = asdict(run_recovery(profile, game, factory, goal, plan,
                                         seed=args.seed, max_steps=args.steps, max_recoveries=args.recoveries))
        print(json.dumps(result, indent=2))
    elif args.command.startswith("hierarchy-"):
        from .hierarchy import Hierarchy, freeze_catalog
        from .plans import benchmark_plan
        from .actions import capabilities_for
        factory, goal = games[game]
        caps = capabilities_for(factory)
        if args.command == "hierarchy-generate":
            _, skills = profile.champion()
            catalog = freeze_catalog(skills, caps)
            model = configured_model(profile, args, max_calls=6)
            env = factory()
            try:
                env.reset(args.seed)
                obs = env.observe()
            finally:
                env.close()
            plan = model.plan_hierarchy(obs, caps, catalog, args.goal or goal)
            print(json.dumps(plan.to_dict(), indent=2))
        else:
            if not 1 <= args.steps <= 1000:
                parser.error("Invalid hierarchy step limit")
            plan = Hierarchy.load(args.spec)
            plan.validate_scope(caps)
            if args.command == "hierarchy-benchmark":
                print(json.dumps(benchmark_plan(profile, game, factory, goal, plan,
                                                max_steps=args.steps), indent=2))
            else:
                profile.bind_environment(game)
                env = factory()
                try:
                    env.reset(args.seed)
                except BaseException:
                    env.close()
                    raise
                print(json.dumps(asdict(run_episode(env, profile, None, goal, plan=plan,
                                                    max_steps=args.steps, mode="hierarchy-play",
                                                    expected_capabilities=caps))))
    elif args.command.startswith("plan-"):
        from .plans import Plan, benchmark_plan
        from .actions import capabilities_for
        if not 1 <= args.steps <= 1000:
            parser.error("Invalid plan step limit")
        plan = Plan.load(args.spec)
        plan.validate_scope(capabilities_for(games[game][0]))
        if args.command == "plan-benchmark":
            print(json.dumps(benchmark_plan(profile, game, games[game][0], games[game][1], plan,
                                            max_steps=args.steps), indent=2))
        else:
            profile.bind_environment(game)
            env = games[game][0]()
            try:
                env.reset(args.seed)
            except BaseException:
                env.close()
                raise
            print(json.dumps(asdict(run_episode(env, profile, None, games[game][1], plan=plan,
                                                max_steps=args.steps, mode="plan-play"))))
    elif args.command.startswith("training-"):
        from .training import TrainingJobs, TrainingSpec
        store = TrainingJobs(profile)
        if args.command == "training-create":
            explorer = args.explorer or ("relative" if game in ("anchors", "moving") else "adaptive")
            spec = TrainingSpec(game, games[game][1], explorer, args.iterations, args.episodes,
                                args.steps, args.allow_efficient_ties, args.autonomous)
            print(store.create(spec, games[game][0]))
        elif args.command == "training-run":
            if not 1 <= args.limit <= 100:
                parser.error("Invalid iteration limit")
            for i in range(args.limit):
                if not store.run_one(args.id, game, games[game][0], resume=i == 0) or store.get(args.id)["state"] != "queued":
                    break
            print(json.dumps(store.get(args.id), indent=2))
        elif args.command == "training-list":
            print(json.dumps(store.list(), indent=2))
        elif args.command == "training-show":
            print(json.dumps(store.get(args.id), indent=2))
        elif args.command == "training-recover":
            store.recover(args.id)
        else:
            store.request(args.id, "pause" if args.command == "training-pause" else "cancel")
    elif args.command.startswith("mechanics-"):
        from .mechanics import MechanicsStore
        if args.command == "mechanics-discover":
            if bool(args.endpoint) != bool(args.model):
                parser.error("--endpoint and --model must be supplied together")
            if args.endpoint and not args.authorize:
                parser.error("Remote hypotheses require explicit --authorize")
            model = configured_model(profile, args, max_calls=3) if args.authorize else None
            report = MechanicsStore(profile).discover(game, games[game][0], games[game][1],
                length=args.length, limit=args.limit, trials=args.trials, model=model, refine=args.refine)
        elif args.command == "mechanics-list":
            report = MechanicsStore(profile).list()
        else:
            report = MechanicsStore(profile).get(args.id)
        print(json.dumps(report, indent=2))
    elif args.command.startswith("hypothesis-"):
        from .hypotheses import HypothesisScheduler
        scheduler = HypothesisScheduler(profile)
        if args.command == "hypothesis-discover":
            print(json.dumps(scheduler.discover(game, games[game][0], limit=args.limit, trials=args.trials)))
        elif args.command == "hypothesis-run":
            if not 1 <= args.limit <= 100:
                parser.error("Invalid hypothesis trial limit")
            if args.discover:
                scheduler.discover(game, games[game][0])
            print(json.dumps(scheduler.run(game, games[game][0], limit=args.limit), indent=2))
        else:
            print(json.dumps(scheduler.list(), indent=2))
    elif args.command.startswith("experiment"):
        store = ExperimentStore(profile)
        if args.command == "experiment-queue":
            with args.spec.open("rb") as fp:
                payload = fp.read(65537)
            if len(payload) > 65536:
                parser.error("Experiment specification too large")
            spec = Experiment.parse(json.loads(payload.decode("utf-8")))
            if spec.environment not in games:
                parser.error("Only resettable reference environments are supported by this CLI")
            if spec.environment != "stages" and default_profile:
                parser.error("Specify a separate --profile for this game")
            from .actions import capabilities_for, action_authorized
            caps = capabilities_for(games[spec.environment][0])
            if not action_authorized(caps, spec.skill.action):
                parser.error("Experiment key or action not authorized for this environment")
            print(store.enqueue(spec))
        elif args.command == "experiment-propose":
            from .actions import capabilities_for
            print(json.dumps(store.propose(game, capabilities=capabilities_for(games[game][0]))))
        elif args.command == "experiment-run":
            if not 1 <= args.limit <= 100:
                parser.error("Invalid trial limit")
            for _ in range(args.limit):
                if not store.run_one(args.id, game, games[game][0]):
                    break
            print(json.dumps(store.get(args.id), indent=2))
        elif args.command == "experiment-recover":
            store.recover(args.id)
        else:
            print(json.dumps(store.list(), indent=2))
    elif args.command == "analyze":
        from .analysis import analyze_session
        print(json.dumps(analyze_session(profile.root, args.session), indent=2))
    elif args.command == "train-demo":
        if not 1 <= args.iterations <= 20 or not 1 <= args.episodes <= 100:
            parser.error("Iterations or episodes outside limits")
        if not 1 <= args.max_calls <= 10000:
            parser.error("Invalid model request budget")
        from .model_config import MODEL_OPTIONS
        if args.offline and (args.endpoint or args.model or args.authorize or any(getattr(args,k,None) is not None for k in MODEL_OPTIONS)):
            parser.error("--offline cannot be combined with endpoint selection or authorization")
        if bool(args.endpoint) != bool(args.model):
            parser.error("--endpoint and --model must be supplied together")
        if not 0 < args.max_age <= 120:
            parser.error("Invalid observation age")
        stored = profile.setting("model_config")
        if args.authorize and not (stored or args.endpoint):
            parser.error("No model configured; register one or supply endpoint and model")
        if stored and not (args.offline or args.authorize or args.endpoint):
            parser.error("Stored model: use --authorize to send screenshots or --offline")
        use_endpoint = bool(args.endpoint or (stored and args.authorize))
        if not use_endpoint and any(getattr(args,k,None) is not None for k in MODEL_OPTIONS):
            parser.error("Model options require a configured and authorized model")
        if args.explorer and (game not in extended_games or use_endpoint):
            parser.error("--explorer is only supported for offline extended-action games")
        explorer = args.explorer or ("relative" if game in ("anchors", "moving") else "adaptive" if game in ("markers", "tictactoe") else "finite")
        model = (configured_model(profile, args, max_calls=args.max_calls)
                 if use_endpoint else
                 create_algorithm(exploration_algorithm(explorer, extended=game in extended_games)))
        if args.resume_explorer:
            if use_endpoint or game not in extended_games or explorer not in ("adaptive", "relative"):
                parser.error("--resume-explorer requires an offline adaptive or relative explorer")
            from .exploration_memory import PersistentExplorer
            from .actions import capabilities_for
            model = PersistentExplorer(profile, game, explorer, capabilities_for(games[game][0]))
        profile.bind_environment(game)
        for i in range(args.iterations):
            print(json.dumps(train_iteration(games[game][0], profile, model, games[game][1],
                                           episodes=args.episodes, max_age=args.max_age,
                                           evaluation_seeds=args.evaluation_seeds,
                                           allow_efficient_ties=args.allow_efficient_ties)))
    elif args.command == "play-demo":
        version, skills = profile.champion()
        if not skills:
            parser.error("No champion; run train-demo first")
        profile.bind_environment(game)
        env = games[game][0]()
        try:
            env.reset(args.seed)
        except BaseException:
            env.close()
            raise
        print(json.dumps(asdict(run_episode(env, profile, None, games[game][1], skills=skills, version=version))))
    elif args.command == "knowledge":
        version, skills = profile.champion()
        print(json.dumps({"version": version, "skills": [s.to_dict() for s in skills], "evidence": profile.history(), "hypotheses": profile.hypotheses(), "candidate_skills": [s.to_dict() for s in profile.candidates()]}, indent=2))
    elif args.command == "live":
        profile.check_environment("windows")
        from .windows import WindowsGame
        from .objectives import VisualObjective
        objective = VisualObjective.load(args.objective) if args.objective else None
        if args.temporal_samples and (objective is not None or args.steps > 256):
            parser.error("Temporal sampling requires at most 256 steps and no visual objective proxy")
        if not 1 <= args.steps <= 1000:
            parser.error("Invalid live step limit")
        model = configured_model(profile, args, max_calls=min(10000, args.steps * 6))
        from .actions import ActionCapabilities
        keys = tuple(k.strip().lower() for k in args.keys.split(",") if k.strip())
        extended = tuple(k.strip() for k in args.actions.split(",") if k.strip())
        buttons = tuple(k.strip() for k in args.buttons.split(",") if k.strip())
        ActionCapabilities(keys, extended, buttons)
        if not keys and not extended:
            parser.error("At least one input capability is required")
        if args.stop_file is not None:
            from .integration import stop_requested
            if not args.stop_file.is_absolute() or stop_requested(args.stop_file):
                parser.error("Stop sentinel must be an absent absolute path in an existing private directory")
        print("Focus the authorized game window now. Press F12 to latch a stop request.", flush=True)
        time.sleep(5)
        version, skills = profile.champion()
        options = {"extended": extended, "buttons": buttons}
        if args.stop_file is not None:
            options["stop_file"] = args.stop_file
        env = WindowsGame(args.hwnd, keys, **options)
        try:
            profile.bind_environment("windows")
        except BaseException:
            env.close()
            raise
        print(json.dumps(asdict(run_episode(env, profile, model, args.goal, skills=skills, learn=args.learn,
                                              max_steps=args.steps, max_age=35, settle=.25, version=version, objective=objective,
                                              temporal_samples=args.temporal_samples))))


if __name__ == "__main__":
    raise SystemExit(main())
