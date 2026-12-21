"""Run paired wall-clock public holdouts through the unmodified reactive-demo CLI."""
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image, __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (740000000, 740000001, 740000002, 740000003, 740000004, 740000005)
LIMITS = dict(seconds=4, interval_ms=40, max_age_ms=100, max_actions=8)
AUDITED_CLI = '''import sys

def deny_socket(event, args):
    if event.startswith("socket."):
        raise RuntimeError("Offline reactive benchmark forbids socket activity")

sys.addaudithook(deny_socket)
from cvplay.cli import main
main(sys.argv[1:])
'''


def _rows(profile, session):
    if not isinstance(session, str) or not re.fullmatch(r"[0-9a-f]{32}", session):
        raise RuntimeError("Invalid fixture session")
    root = profile / "sessions" / session
    log = root / "events.jsonl"
    with log.open("rb") as handle:
        data = handle.read(64 * 1024 + 1)
    if len(data) > 64 * 1024:
        raise RuntimeError("Unexpected fixture log size")
    return root, [json.loads(line) for line in data.splitlines()]


def _green_progress(root, name):
    if not isinstance(name, str) or not re.fullmatch(r"[0-9a-f]{64}\.png", name):
        raise RuntimeError("Invalid fixture frame name")
    with Image.open(root / name) as frame:
        if frame.size != (240, 160) or frame.mode != "RGB":
            raise RuntimeError("Wrong fixture frame shape")
        return sum(frame.getpixel((x, 12)) == (60, 220, 80) for x in (12, 30, 48))


def _trial(profile, catalog, seed):
    cmd = [sys.executable, "-B", "-c", AUDITED_CLI, "--profile", str(profile),
           "reactive-demo", "--skills", str(catalog), "--seed", str(seed)]
    for key, value in LIMITS.items():
        cmd += ["--" + key.replace("_", "-"), str(value)]
    report = json.loads(subprocess.run(cmd, cwd=ROOT, timeout=60, capture_output=True,
                                       check=True, text=True, encoding="utf-8").stdout)
    root, rows = _rows(profile, report.pop("session"))
    starts = [row for row in rows if row["event"] == "initial_observation"]
    requests = [row for row in rows if row["event"] == "action_request"]
    results = [row for row in rows if row["event"] == "action_result"]
    if (len(starts) != 1 or rows[-1]["event"] != "session_end" or
            rows[-1]["steps"] != report["actions"] or
            len(results) != report["actions"] or
            len(requests) not in (len(results), len(results) + 1) or
            report["model_calls"] != 0 or report["http_requests"] != 0 or
            report["unknown_rewards"] != 0 or report["promotion"]):
        raise RuntimeError("Unexpected reactive recording or non-local result")
    initial = starts[0]["frame"]
    if _green_progress(root, initial) != 0:
        raise RuntimeError("Fixture start already has progress")
    rewards, progress = [], 0
    for step, row in enumerate(results):
        current = _green_progress(root, row["after"])
        if (row["step"] != step or requests[step]["step"] != step or
                row["reward_source"] != "native" or row["reward"] not in (-1, 1) or
                current != progress + (row["reward"] == 1) or
                row["terminal"] is not (current == 3)):
            raise RuntimeError("Fixture progress does not match recorded outcomes")
        progress = current
        rewards.append(row["reward"])
    if report["terminal"] is not (progress == 3) or report["reward"] != (sum(rewards) if rewards else None):
        raise RuntimeError("Fixture progress does not match CLI report")
    return dict(report, rendered_goal=progress == 3, initial_frame=initial,
                jumps=progress, failed_jumps=rewards.count(-1),
                unmatched_final_request=len(requests) > len(results))


def main():
    catalogs = {
        "fixed_key": (ROOT / "examples/reactive-hurdles.json", "c435db26a45d5aa644fce39a3cacc9b7c44fea80ab26a1f290afb7b272862d08"),
        "visible_cue": (ROOT / "examples/reactive-hurdles-cue.json", "facd160c02321d39b09409ddb9aece78877f5c2a122056cb920d142b5928c1ff"),
    }
    for path, digest in catalogs.values():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Benchmark catalog differs from the frozen bytes")
    pairs = []
    with TemporaryDirectory(prefix="cv-play-reactive-holdout-") as temp:
        for index, seed in enumerate(SEEDS):
            order = tuple(catalogs) if index % 2 == 0 else tuple(reversed(catalogs))
            runs = {arm: _trial(Path(temp) / f"{seed}-{arm}", catalogs[arm][0], seed) for arm in order}
            same = len({v["initial_frame"] for v in runs.values()}) == 1
            pairs.append(dict(seed=seed, order=order, initial_frames_match=same, runs=runs))
    print(json.dumps(dict(schema_version=1, fixture="reactive-hurdles", host_wall_clock=True,
                          runtime=dict(system=sys.platform, python=sys.version.split()[0],
                                       pointer_bits=struct.calcsize("P") * 8, pillow=pillow_version),
                          catalogs={arm: value[1] for arm, value in catalogs.items()},
                          limits=LIMITS, socket_audit_enabled=True, native_desktop=False, pairs=pairs), indent=2))


if __name__ == "__main__":
    main()
