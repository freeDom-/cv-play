"""Run the independent neural experiments inside the single Linux CI job."""

import argparse
import hashlib
import io
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from scripts.neural_ci_manifest import EXPERIMENTS


def _signal_group(process, signum):
    try:
        os.killpg(process.pid, signum)
        return True
    except ProcessLookupError:
        return False


def _stop_all(running):
    for process in running:
        _signal_group(process, signal.SIGTERM)
    end = time.monotonic() + 1
    while time.monotonic() < end and any(
        _signal_group(process, 0) for process in running
    ):
        for process in running:
            process.poll()
        time.sleep(0.05)
    for process in running:
        _signal_group(process, signal.SIGKILL)
        process.wait()


def _rss_kib(process):
    try:
        for line in Path(f"/proc/{process.pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except FileNotFoundError:
        pass
    return 0


def run(experiments, workers):
    if sys.platform != "linux" or workers not in (1, 2):
        raise ValueError("Neural CI requires Linux and one or two workers")
    experiments = tuple(experiments)
    names = [name for name, _ in experiments]
    if not names or len(set(names)) != len(names) or not all(names):
        raise ValueError("Expected a nonempty manifest of unique experiments")
    for name, source in experiments:
        if not source.strip():
            raise ValueError(f"Empty experiment: {name}")
        compile(source, name, "exec")

    cancelled = 0

    def request_stop(signum, _frame):
        nonlocal cancelled
        cancelled = cancelled or signum

    # Latch signals instead of raising in the narrow window between Popen
    # and registration, so cleanup never loses a running process.
    watched = (signal.SIGINT, signal.SIGTERM)
    previous = {sig: signal.signal(sig, request_stop) for sig in watched}
    running = {}
    next_trial = completed = failed = peak_running = peak_rss = 0
    start = time.monotonic()
    try:
        temp_dir = tempfile.gettempdir()
        min_scratch = shutil.disk_usage(temp_dir).free
        next_sample = start
        while not cancelled and (next_trial < len(experiments) or running):
            while not cancelled and len(running) < workers and next_trial < len(experiments):
                name, source = experiments[next_trial]
                payload = source.encode("utf-8")
                digest = hashlib.sha256(payload).hexdigest()
                print(f"START {next_trial + 1}/{len(experiments)} {name} sha256={digest}", flush=True)
                if cancelled:
                    break
                output = tempfile.TemporaryFile()
                registered = False
                try:
                    with tempfile.TemporaryFile() as child_input:
                        child_input.write(payload)
                        child_input.seek(0)
                        if cancelled:
                            break
                        process = subprocess.Popen(
                            [sys.executable, "-"], stdin=child_input, stdout=output,
                            stderr=subprocess.STDOUT, start_new_session=True,
                        )
                        running[process] = name, output, time.monotonic()
                        registered = True
                finally:
                    if not registered:
                        output.close()
                next_trial += 1
                peak_running = max(peak_running, len(running))

            now = time.monotonic()
            if now >= next_sample:
                peak_rss = max(peak_rss, sum(_rss_kib(process) for process in running))
                min_scratch = min(min_scratch, shutil.disk_usage(temp_dir).free)
                next_sample = now + 1

            for process, (name, output, launched) in tuple(running.items()):
                code = process.poll()
                if code is None:
                    continue
                orphaned = _signal_group(process, 0)
                if orphaned:
                    _stop_all([process])
                del running[process]
                completed += 1
                failed += int(code != 0 or orphaned)
                print(
                    f"END {name}: exit={code} orphaned={orphaned} elapsed_s={time.monotonic()-launched:.2f}",
                    flush=True,
                )
                output.seek(0)
                with io.TextIOWrapper(output, encoding="utf-8", errors="replace") as log:
                    shutil.copyfileobj(log, sys.stdout)
                sys.stdout.flush()
            if not cancelled and (running or next_trial < len(experiments)):
                time.sleep(0.05)
    finally:
        try:
            _stop_all(running)
        finally:
            for _, output, _ in running.values():
                output.close()
            for sig, prior in previous.items():
                signal.signal(sig, prior)

    print(
        f"NEURAL_CI completed={completed}/{len(experiments)} failed={failed} signal={cancelled} "
        f"workers={workers} peak_running={peak_running} cpu_affinity={len(os.sched_getaffinity(0))} "
        f"sampled_peak_child_rss_kib={peak_rss} min_scratch_free_mib={min_scratch // 2**20} "
        f"elapsed_s={time.monotonic()-start:.2f}",
        flush=True,
    )
    if cancelled:
        return 128 + cancelled
    return int(completed != len(experiments) or failed != 0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args(argv)
    if len(EXPERIMENTS) != 25:
        parser.error("Expected all 25 neural experiments")
    return run(EXPERIMENTS, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
