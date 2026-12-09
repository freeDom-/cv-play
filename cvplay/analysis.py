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
    reward_sources = {}
    proxy_observed = False
    terminal = False
    http_requests = None
    model_calls = None
    model_telemetry = None
    last = None
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            event = json.loads(line)
            last = event["event"]
            if last == "initial_observation":
                terminal = event["terminal"]
                proxy_observed |= event.get("terminal_source") == "visual_proxy"
            elif last in ("session_end","session_error"):
                if last == "session_end":
                    terminal = event["terminal"]
                http_requests = event.get("http_requests")
                model_calls = event.get("model_calls")
            elif last == "model_telemetry":
                model_telemetry = {key:event.get(key) for key in ("completion_tokens","reasoning_tokens",
                    "completions_with_usage","completions_with_reasoning_usage","structured_fallbacks","token_retries",
                    "last_completion")}
            elif last == "action_request":
                pending[event["step"]] = event
                requests[event["source"]] += 1
            elif last == "action_result":
                request = pending.pop(event["step"], None)
                if request is None:
                    incomplete.append(event["step"])
                    continue
                key = request["key"]
                reward = event["reward"]
                source = event.get("reward_source", "native")
                proxy_observed |= source == "visual_proxy"
                outcome = "unknown" if reward is None else "positive" if reward > 0 else "nonpositive"
                reward_sources.setdefault(source, Counter())[outcome] += 1
                (unknown if reward is None else successes if reward > 0 else failures)[key] += 1
                if request["before"] == event["after"]:
                    unchanged[key] += 1
                terminal = event["terminal"]
    suggestions = []
    if failures:
        suggestions.append({"type": "test_alternative_actions", "keys": sorted(failures), "reason": "Non-positive observed reward"})
    if unchanged:
        suggestions.append({"type": "investigate_no_visual_change", "keys": sorted(unchanged), "reason": "Screen did not change; action effect is uncertain"})
    if proxy_observed:
        suggestions.append({"type": "validate_visual_objective", "reason": "User-configured visual proxy is not native game feedback"})
    if unknown:
        suggestions.append({"type": "discover_objective_metric", "reason": "Unknown rewards cannot validate a skill"})
    if pending or incomplete or last != "session_end":
        suggestions.append({"type": "inspect_interrupted_session", "reason": "Recording lacks a complete result or normal ending"})
    if not terminal:
        suggestions.append({"type": "investigate_incomplete_objective", "reason": "No confirmed terminal outcome"})
    return {"session": session_id, "successful_keys": dict(successes), "nonpositive_keys": dict(failures),
            "unknown_keys": dict(unknown), "unchanged_keys": dict(unchanged), "decision_sources": dict(requests),
            "terminal": terminal, "http_requests": http_requests, "model_calls": model_calls, "reward_sources": {source: dict(counts) for source, counts in reward_sources.items()},
            **({"model_telemetry":model_telemetry} if model_telemetry is not None else {}),
            "complete_recording": last == "session_end" and not pending and not incomplete,
            "improvements": suggestions}
