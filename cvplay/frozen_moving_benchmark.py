"""Measure the exact offline frozen Moving Play path without a CI timing gate."""
from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path
import struct
import sys
import time

import PIL

from .frozen_mixed_play import play


SEEDS = (731241000, 731241001, 731241002, 731241003)
MAX_ROUNDS = 16
STAGES = ("capture", "local_decision", "recapture", "dispatch", "post_capture", "completed_tick")


def _summary(values):
    if not values:
        return dict(samples=0, p50=None, p95=None, maximum=None)
    values = sorted(values)
    def percentile(p):
        return round(values[math.ceil(p * len(values)) - 1], 3)
    return dict(samples=len(values), p50=percentile(.5), p95=percentile(.95),
                maximum=round(values[-1], 3))


def _runtime_metadata():
    # platform.system()/machine() can query a hostname if os.uname is absent.
    # This offline benchmark reports only local runtime information.
    uname = getattr(os, "uname", None)
    return dict(system=sys.platform, machine=uname().machine if uname is not None else None,
                pointer_bits=struct.calcsize("P") * 8, python=sys.version.split()[0],
                pillow=PIL.__version__)


def benchmark(snapshot, expected_digest, *, authorize=False, rounds=8):
    if authorize is not True:
        raise ValueError("Explicit offline frozen Play authorization required")
    if type(rounds) is not int or not 1 <= rounds <= MAX_ROUNDS:
        raise ValueError(f"Rounds must be between 1 and {MAX_ROUNDS}")
    samples = {stage: [] for stage in STAGES}
    runs, play_wall = [], []
    for i in range(rounds):
        offset = i % len(SEEDS)
        for seed in SEEDS[offset:] + SEEDS[:offset]:
            start = time.monotonic()
            report = play(snapshot, expected_digest, authorize=True, seed=seed, _measure_latency=True)
            play_wall.append((time.monotonic() - start) * 1000)
            for stage in STAGES:
                samples[stage].extend(report["latency_samples_ms"].get(stage, ()))
            # Native terminal/reward are fixture outcomes, not visual proxies.
            runs.append(dict(round=i + 1, seed=seed, actions=report["actions"],
                             terminal=report["terminal"], reward=report["reward"], stop=report["stop"],
                             stale_skips=report["stale_skips"],
                             model_requests=report["reasoning_requests"], http_requests=report["http_requests"]))
    metrics = {stage: _summary(values) for stage, values in samples.items()}
    metrics["full_play_call"] = _summary(play_wall)
    return dict(schema_version=1, fixture="moving-stock-mixed-v2", snapshot_sha256=expected_digest,
                rounds=rounds, seeds=SEEDS, runs=runs,
                positive_terminal_runs=sum(r["terminal"] and r["reward"] is not None and r["reward"] > 0
                                           for r in runs),
                model_requests=sum(r["model_requests"] for r in runs),
                http_requests=sum(r["http_requests"] for r in runs), native_desktop=False,
                reward_authority="trusted_offline_simulator",
                timing_ms=metrics, clock="host_monotonic_wall", percentile="nearest_rank",
                runtime=_runtime_metadata())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--rounds", type=int, default=8, help=f"1–{MAX_ROUNDS} rounds of four fixed resets")
    parser.add_argument("--authorize", action="store_true", required=True)
    args = parser.parse_args()
    try:
        report = benchmark(args.snapshot, args.expected_sha256, authorize=args.authorize, rounds=args.rounds)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
