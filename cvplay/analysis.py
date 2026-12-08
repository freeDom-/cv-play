"""Deterministic post-session analysis; no access to the game or model required."""
from collections import Counter
import json
from pathlib import Path
import re


def analyze_session(root: Path, session_id: str) -> dict:
    if not re.fullmatch(r"[0-9a-f]{32}", session_id):
        raise ValueError("Invalid session identifier")
    path = root / "sessions" / session_id / "events.jsonl"
    pending = {}
    failures = Counter()
    successes = Counter()
    unknown = Counter()
    unchanged = Counter()
    incomplete = []
    requests = Counter()
    terminal = False
    last = None
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            event = json.loads(line)
            last = event["event"]
            if last == "action_request":
                pending[event["step"]] = event
                requests[event["source"]] += 1
            elif last == "action_result":
                request = pending.pop(event["step"], None)
                if request is None:
                    incomplete.append(event["step"])
                    continue
                key = request["key"]
                reward = event["reward"]
                (unknown if reward is None else successes if reward > 0 else failures)[key] += 1
                if request["before"] == event["after"]:
                    unchanged[key] += 1
                terminal = event["terminal"]
    suggestions = []
    if failures:
        suggestions.append({"type": "test_alternative_actions", "keys": sorted(failures), "reason": "Non-positive observed reward"})
    if unchanged:
        suggestions.append({"type": "investigate_no_visual_change", "keys": sorted(unchanged), "reason": "Screen did not change; action effect is uncertain"})
    if unknown:
        suggestions.append({"type": "discover_objective_metric", "reason": "Unknown rewards cannot validate a skill"})
    if pending or incomplete or last != "session_end":
        suggestions.append({"type": "inspect_interrupted_session", "reason": "Recording lacks a complete result or normal ending"})
    if not terminal:
        suggestions.append({"type": "investigate_incomplete_objective", "reason": "No confirmed terminal outcome"})
    return {"session": session_id, "successful_keys": dict(successes), "nonpositive_keys": dict(failures),
            "unknown_keys": dict(unknown), "unchanged_keys": dict(unchanged), "decision_sources": dict(requests),
            "terminal": terminal, "complete_recording": last == "session_end" and not pending and not incomplete,
            "improvements": suggestions}
