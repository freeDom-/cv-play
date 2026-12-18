"""Bounded paired discovery measurements; never grants native qualification."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

CASES = ("marble-age-183", "roguelike-184")
ARMS = ("first", "resumed", "scratch")
COSTS = ("actions", "repeated_probes", "model_requests", "elapsed_ms")
OUTCOMES = ("success", "failure", "unknown", "not_run")
ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
SHA = re.compile(r"[0-9a-f]{40}")
SESSION = re.compile(r"[0-9a-f]{32}")
MAX_REPORT_BYTES = 256 * 1024
MAX_PAIRS = 64
LIMIT = 86_400_000


def _object(value, keys, label):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError(f"{label}: expected exactly {', '.join(keys)}")
    return value


def _match(value, pattern, label):
    if type(value) is not str or pattern.fullmatch(value) is None:
        raise ValueError(f"{label}: invalid identifier")
    return value


def _counts(value, label):
    _object(value, COSTS, label)
    for key in COSTS:
        if type(value[key]) is not int or not 0 <= value[key] <= LIMIT:
            raise ValueError(f"{label}: invalid {key}")
    if value["repeated_probes"] > value["actions"]:
        raise ValueError(f"{label}: repeated_probes exceeds actions")


def _trial(value, budget, used, label):
    _object(value, ("outcome", "session", "cost"), label)
    outcome = value["outcome"]
    if outcome not in OUTCOMES:
        raise ValueError(f"{label}: invalid outcome")
    if outcome == "not_run":
        if value["session"] is not None or value["cost"] is not None:
            raise ValueError(f"{label}: an unrun trial cannot report costs or evidence")
        return
    session = _match(value["session"], SESSION, label)
    if session in used:
        raise ValueError(f"{label}: recording reused across benchmark trials")
    used.add(session)
    _counts(value["cost"], label)
    if any(value["cost"][k] > budget[k] for k in COSTS):
        raise ValueError(f"{label}: cost exceeds declared matched budget")


def _arm_rows(pairs, arm):
    rows = (pair["trials"][arm] for pair in pairs)
    counts = dict.fromkeys(OUTCOMES, 0)
    for row in rows:
        counts[row["outcome"]] += 1
    return counts


def _contrast(pairs, baseline):
    complete = []
    successful = []
    outcomes = {left: dict.fromkeys(OUTCOMES, 0) for left in OUTCOMES}
    for pair in pairs:
        left, right = (pair["trials"][arm] for arm in (baseline, "resumed"))
        outcomes[left["outcome"]][right["outcome"]] += 1
        if left["cost"] is None or right["cost"] is None:
            continue
        row = dict(id=pair["id"], change={k: right["cost"][k] - left["cost"][k] for k in COSTS})
        complete.append(row)
        if left["outcome"] == right["outcome"] == "success":
            successful.append((left["cost"], right["cost"]))
    totals = {k: sum(row["change"][k] for row in complete) for k in COSTS}
    base_probes = sum(left["repeated_probes"] for left, _ in successful)
    delta_probes = sum(left["repeated_probes"] - right["repeated_probes"] for left, right in successful)
    return dict(measured_pairs=len(complete), excluded_unrun_pairs=len(pairs) - len(complete),
                outcome_pairs=outcomes, per_pair=complete,
                total_change=totals if complete else None,
                paired_successes=len(successful),
                repeat_probe_reduction_percent=(round(100 * delta_probes / base_probes, 2)
                                                if base_probes else None))


def measure(report):
    """Validate a declared paired protocol, preserving failures and unknowns."""
    _object(report, ("schema_version", "source", "build", "backend", "pairs"), "report")
    if type(report["schema_version"]) is not int or report["schema_version"] != 1:
        raise ValueError("unsupported schema version")
    source, backend = report["source"], report["backend"]
    if ((source == "fixture" and backend != "fixture") or
            (source == "operator_capture" and backend not in ("windows", "linux-x11")) or
            source not in ("fixture", "operator_capture")):
        raise ValueError("source/backend combination cannot be used for this retest")
    _match(report["build"], SHA, "build")
    pairs = report["pairs"]
    if type(pairs) is not list or not 1 <= len(pairs) <= MAX_PAIRS:
        raise ValueError(f"expected 1–{MAX_PAIRS} pairs")
    used, pair_ids = set(), set()
    groups = {case: [] for case in CASES}
    for pair in pairs:
        _object(pair, ("id", "case", "budget", "trials"), "pair")
        name, case = _match(pair["id"], ID, "pair"), pair["case"]
        if name in pair_ids or case not in CASES:
            raise ValueError("duplicate or unknown benchmark pair")
        pair_ids.add(name)
        _counts(pair["budget"], name)
        _object(pair["trials"], ARMS, name)
        for arm in ARMS:
            _trial(pair["trials"][arm], pair["budget"], used, f"{name}/{arm}")
        if (pair["trials"]["resumed"]["outcome"] != "not_run" and
                pair["trials"]["first"]["outcome"] == "not_run"):
            raise ValueError(f"{name}: resumed trial requires a first trial")
        groups[case].append(pair)
    return dict(schema_version=1, source=source, build=report["build"], backend=backend,
                native_qualified=False, evidence_verified=False,
                cases={case: dict(
                    status="unverified" if any(p["trials"][a]["cost"] is not None
                                               for p in rows for a in ARMS) else "not_run",
                    pairs=len(rows), outcomes={arm: _arm_rows(rows, arm) for arm in ARMS},
                    first_vs_resumed=_contrast(rows, "first"),
                    scratch_vs_resumed=_contrast(rows, "scratch"))
                       for case, rows in groups.items()})


def template(build, backend):
    _match(build, SHA, "build")
    return dict(schema_version=1, source="fixture" if backend == "fixture" else "operator_capture",
                build=build, backend=backend, pairs=[
                    dict(id=f"{case}-01", case=case,
                         budget=dict(actions=30, repeated_probes=30, model_requests=4, elapsed_ms=45000),
                         trials={arm: dict(outcome="not_run", session=None, cost=None) for arm in ARMS})
                    for case in CASES])


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _read(path):
    if not path.is_file():
        raise ValueError("report must be a regular file")
    with path.open("rb") as stream:
        raw = stream.read(MAX_REPORT_BYTES + 1)
    if len(raw) > MAX_REPORT_BYTES:
        raise ValueError("report exceeds byte limit")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("template", help="print a blank operator or fixture report")
    pack.add_argument("--build", required=True, help="exact 40-hex source commit")
    pack.add_argument("--backend", choices=("fixture", "windows", "linux-x11"), required=True)
    check = commands.add_parser("measure", help="measure a completed or partial report")
    check.add_argument("report", type=Path)
    args = parser.parse_args(argv)
    try:
        result = template(args.build, args.backend) if args.command == "template" else measure(_read(args.report))
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
