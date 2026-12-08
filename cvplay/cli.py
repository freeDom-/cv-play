"""Local command-line application."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

from .demo import DemoGame, ExplorationModel
from .engine import run_episode, train_iteration
from .models import OpenAIModel
from .storage import Profile


def main(argv=None):
    parser = argparse.ArgumentParser(prog="cv-play")
    parser.add_argument("--profile", type=Path, default=Path(".cv-play/demo"))
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("train-demo", help="Train and benchmark using an offline visual test game")
    demo.add_argument("--iterations", type=int, default=2)
    demo.add_argument("--episodes", type=int, default=4)
    demo.add_argument("--endpoint", help="Optional real OpenAI-compatible vision endpoint")
    demo.add_argument("--model", help="Model identifier for the endpoint")
    demo.add_argument("--max-calls", type=int, default=200)
    play = sub.add_parser("play-demo", help="Play using the persisted champion without a model")
    play.add_argument("--seed", type=int, default=0)
    sub.add_parser("knowledge", help="Inspect recent evidence and active champion")
    analysis = sub.add_parser("analyze", help="Analyze a recorded session")
    analysis.add_argument("session")
    sub.add_parser("windows", help="List available Windows game windows")
    live = sub.add_parser("live", help="Experimental foreground Windows gameplay")
    live.add_argument("--hwnd", type=int, required=True)
    live.add_argument("--keys", required=True, help="Comma-separated authorized keys")
    live.add_argument("--goal", required=True)
    live.add_argument("--endpoint", required=True, help="OpenAI-compatible base URL, typically ending in /v1")
    live.add_argument("--model", required=True)
    live.add_argument("--steps", type=int, default=10)
    live.add_argument("--learn", action="store_true", help="Record hypotheses and evidence")
    live.add_argument("--objective", type=Path, help="Optional user-configured visual objective JSON (experimental proxy)")
    live.add_argument("--authorize", action="store_true", help="Authorize keyboard control and sending game screenshots to the selected endpoint")
    args = parser.parse_args(argv)
    if args.command == "windows":
        from .windows import list_windows
        for hwnd, title in list_windows():
            print(f"{hwnd}\t{title}")
        return
    if args.command == "live":
        if not args.authorize:
            parser.error("--authorize is required for capture, external model requests and input")
        if args.profile == Path(".cv-play/demo"):
            parser.error("Specify a separate --profile before the live subcommand")
    profile = Profile(args.profile)
    if args.command == "analyze":
        from .analysis import analyze_session
        print(json.dumps(analyze_session(profile.root, args.session), indent=2))
    elif args.command == "train-demo":
        if not 1 <= args.iterations <= 20 or not 1 <= args.episodes <= 100:
            parser.error("Iterations or episodes outside limits")
        if bool(args.endpoint) != bool(args.model):
            parser.error("--endpoint and --model must be supplied together")
        model = (OpenAIModel(args.endpoint, args.model, os.environ.get("CV_PLAY_API_KEY", ""), max_calls=args.max_calls)
                 if args.endpoint else ExplorationModel())
        for i in range(args.iterations):
            print(json.dumps(train_iteration(DemoGame, profile, model, "Complete three stages", episodes=args.episodes, seed=i*args.episodes)))
    elif args.command == "play-demo":
        version, skills = profile.champion()
        if not skills:
            parser.error("No champion; run train-demo first")
        env = DemoGame()
        env.reset(args.seed)
        print(json.dumps(asdict(run_episode(env, profile, None, "Complete three stages", skills=skills, version=version))))
    elif args.command == "knowledge":
        version, skills = profile.champion()
        print(json.dumps({"version": version, "skills": [s.to_dict() for s in skills], "evidence": profile.history(), "hypotheses": profile.hypotheses(), "candidate_skills": [s.to_dict() for s in profile.candidates()]}, indent=2))
    elif args.command == "live":
        from .windows import WindowsGame
        from .objectives import VisualObjective
        objective = VisualObjective.load(args.objective) if args.objective else None
        model = OpenAIModel(args.endpoint, args.model, os.environ.get("CV_PLAY_API_KEY", ""), max_calls=args.steps)
        print("Focus the authorized game window now. Press F12 to latch a stop request.", flush=True)
        time.sleep(5)
        version, skills = profile.champion()
        env = WindowsGame(args.hwnd, tuple(k.strip().lower() for k in args.keys.split(",")))
        print(json.dumps(asdict(run_episode(env, profile, model, args.goal, skills=skills, learn=args.learn,
                                              max_steps=args.steps, max_age=35, settle=.25, version=version, objective=objective))))


if __name__ == "__main__":
    main()
