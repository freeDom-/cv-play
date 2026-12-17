"""Measure the SQL lookup layer on reproducible synthetic records, not real games."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
import json
import math
import platform
import random
import sqlite3
import tempfile
import time
import tracemalloc

from cvplay.discovery_states import _insert, _lookup, _row, _schema


SCOPE = "benchmark-scope"
CONTEXT = "0" * 64


def rows_for(size):
    rng = random.Random(4711)
    for i in range(size):
        yield _row(SCOPE, f"{i:064x}", CONTEXT, (rng.getrandbits(64), rng.randbytes(192)), "fixture", i)


def percentile(values, proportion):
    return round(sorted(values)[math.ceil(len(values) * proportion) - 1], 4)


def run(size, queries):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "index.sqlite3"
        start = time.perf_counter()
        with closing(sqlite3.connect(path)) as db, db:
            _schema(db)
            _insert(db, rows_for(size))
        build_seconds = time.perf_counter() - start
        want = set(random.Random(552).sample(range(size), queries))
        workload = [row for i, row in enumerate(rows_for(size)) if i in want]
        warm_exact, warm_near, fresh_near = [], [], []
        outcomes = {}
        with closing(sqlite3.connect(path)) as db:
            for _, exact, context, bits, rgb, *unused in workload:
                for kind, qhash, features, samples in (
                    ("exact", exact, (int(bits, 16), rgb), warm_exact),
                    ("near", "f" * 64, (int(bits, 16) ^ 1, rgb), warm_near),
                ):
                    start = time.perf_counter_ns()
                    decision = _lookup(db, SCOPE, qhash, features, context)
                    samples.append((time.perf_counter_ns() - start) / 1e6)
                    key = f"{kind}:{decision['status']}"
                    outcomes[key] = outcomes.get(key, 0) + 1
                    if decision["match"] and decision["match"]["sha256"] != exact:
                        raise AssertionError("Unexpected synthetic state match")
        for _, _, context, bits, rgb, *unused in workload:
            start = time.perf_counter_ns()
            with closing(sqlite3.connect(path)) as db:
                _lookup(db, SCOPE, "f" * 64, (int(bits, 16) ^ 1, rgb), context)
            fresh_near.append((time.perf_counter_ns() - start) / 1e6)
        tracemalloc.start()
        try:
            with closing(sqlite3.connect(path)) as db:
                for _, _, context, bits, rgb, *unused in workload:
                    _lookup(db, SCOPE, "f" * 64, (int(bits, 16) ^ 1, rgb), context)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return dict(entries=size, queries=queries, seconds_to_build=round(build_seconds, 3),
                    index_bytes=path.stat().st_size, python_lookup_peak_bytes=peak,
                    p95_ms=dict(warm_exact=percentile(warm_exact, .95),
                                warm_near=percentile(warm_near, .95),
                                fresh_connection_near=percentile(fresh_near, .95)),
                    outcomes=outcomes)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--entries", type=int, nargs="+", default=[1000, 10000, 100000])
    parser.add_argument("--queries", type=int, default=128)
    args = parser.parse_args()
    if not 1 <= args.queries <= 1000 or len(args.entries) > 10 or any(
            not args.queries <= n <= 100_000 for n in args.entries):
        parser.error("Use up to 10 index sizes, up to 100,000 rows and up to 1,000 queries per size")
    print(json.dumps(dict(python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                          machine=platform.machine(), system=platform.system(),
                          synthetic=True, cold_os_cache=False, measured_scope="SQL only",
                          runs=[run(n, args.queries) for n in args.entries]), indent=2))


if __name__ == "__main__":
    main()
