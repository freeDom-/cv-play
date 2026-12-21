"""Actual local CLI qualification and admission negatives for appearance pins."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from threading import Event, local

from PIL import Image
import pytest

from cvplay import frozen_mixed_play as frozen, moving_appearance_scope as scoped
from cvplay.core import Observation
from cvplay.live_learning import LearningLedger
from cvplay.live_learning_run import run
from cvplay.moving import APPEARANCES, APPEARANCE_DOMAIN, MovingPuzzle
from cvplay.storage import Profile, canonical

SOURCE = Path(__file__).resolve().parents[1]
NO_SOCKETS = """
import sys
def deny(event, _):
    if event.startswith("socket."):
        raise AssertionError("offline test forbids socket activity")
sys.addaudithook(deny)
from cvplay.cli import main
main()
"""
STOCK_LAYOUTS = (731240100, 731240101, 731240102, 731240103)
SAND_LAYOUTS = (731240110, 731240111, 731240112, 731240113)
SELECTED = ("--moving-domain", APPEARANCE_DOMAIN)


def cli(home, *args, error=None):
    child = subprocess.run([sys.executable, "-c", NO_SOCKETS, *map(str, args)], cwd=home, timeout=30,
                           env=dict(os.environ, PYTHONPATH=str(SOURCE), PYTHONDONTWRITEBYTECODE="1"),
                           capture_output=True, text=True)
    if error is not None:
        allowed = (error,) if isinstance(error, str) else error
        assert child.returncode == 2 and any(msg in child.stderr for msg in allowed), child.stderr
        assert not child.stdout and "Traceback" not in child.stderr and "private-field-data" not in child.stderr
        return
    assert child.returncode == 0, child.stderr
    return json.loads(child.stdout)


def train(home, profile, case, *, episodes=6, error=None):
    return cli(home, "--profile", profile, "learn-live-offline", "--game", "moving", "--variant", "mixed-v2",
               "--authorize", "--authorize-learning", "--seconds", "12", "--max-actions", "64",
               "--episodes", episodes, *SELECTED, "--moving-appearance", case, error=error)


def freeze(home, profile, target, *, error=None):
    return cli(home, "--profile", profile, "freeze-moving-offline", "--output", target, *SELECTED, error=error)


def play(home, target, digest, case, seed, *, error=None):
    return cli(home, "play-moving-frozen-offline", "--snapshot", target, "--expected-sha256", digest,
               "--authorize", *SELECTED, "--moving-appearance", case, "--seed", seed, error=error)


def ledger(directory):
    return LearningLedger(Profile(directory), "moving", frozen.CAPS,
                          variant="mixed-v2", moving_domain=APPEARANCE_DOMAIN)


def db_path(directory):
    return directory / "knowledge.sqlite3"


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    home = tmp_path_factory.mktemp("moving-appearance-fit")
    directory = home / "profile"
    a, b = home / "stock.json", home / "stock-sand.json"
    first = train(home, directory, "stock")
    assert all(r["committed"] for r in first["episodes"])
    assert [r["seed"] for r in first["episodes"]] == list(range(320000000, 320000006))
    a_report = freeze(home, directory, a)
    assert a_report["coverage"] == ["stock"] and a_report["approval"] is False
    cli(home, "--profile", directory, "freeze-moving-offline", "--output", home / "no-legacy.json",
        error="episode scope")
    inc_before = a.read_bytes()
    second = train(home, directory, "sand")
    assert all(r["committed"] for r in second["episodes"])
    assert [r["seed"] for r in second["episodes"]] == list(range(320000006, 320000012))
    b_report = freeze(home, directory, b)
    assert b_report["coverage"] == ["sand", "stock"] and b_report["approval"] is False
    assert a.read_bytes() == inc_before and a_report["sha256"] == sha256(inc_before).hexdigest()
    a_rows, b_rows = [json.loads(p.read_bytes()) for p in (a, b)]
    assert b_rows["rows"][:len(a_rows["rows"])] == a_rows["rows"]
    assert b_rows["episodes"][:6] == a_rows["episodes"]
    assert [ep["ordinal"] for ep in b_rows["episodes"]] == list(range(1, 7)) * 2
    assert [ep["batch"] for ep in b_rows["episodes"]] == [first["batch_id"]] * 6 + [second["batch_id"]] * 6
    assert sum(ep["trials"] for ep in b_rows["episodes"]) == len(b_rows["rows"])
    training = ledger(directory).training_frames()
    directory.rename(home / "retained-source")
    return ((a, a_report["sha256"]), (b, b_report["sha256"]), home / "retained-source", training)


def test_stock_add_sand_and_explicit_rollback_with_visible_goals(fitted, tmp_path):
    a, b, retained, (initials, befores) = fitted
    source = db_path(retained)
    source_digest = sha256(source.read_bytes()).hexdigest()
    for case, seeds in (("stock", STOCK_LAYOUTS), ("sand", SAND_LAYOUTS)):
        goal = Observation.from_image(Image.new("RGB", (320, 240), APPEARANCES[case])).digest
        reports = {}
        for seed in seeds:
            for name, artifact in (("incumbent", a), ("candidate", b), ("rollback", a)):
                if case == "sand" and artifact == a:
                    play(tmp_path, *artifact, case, seed, error="not qualified")
                    continue
                out = play(tmp_path, *artifact, case, seed)
                assert out["initial_frame"] not in initials
                assert out["actions"] == out["local_actions"] == 2 and out["terminal"] and out["reward"] == 2
                assert [r["kind"] for r in out["trace"]] == ["click", "drag"]
                assert all(r["before"] not in befores for r in out["trace"])
                assert out["trace"][-1]["after"] == goal
                assert out["snapshot_sha256"] == artifact[1] and out["moving_appearance"] == case
                assert out["http_requests"] == out["reasoning_requests"] == out["learning"]["staged_trials"] == 0
                assert out["promotion"] is out["recording_retained"] is out["native_desktop"] is False
                reports[name] = out["trace"]
            if case == "stock":
                assert reports["incumbent"] == reports["candidate"] == reports["rollback"]
    assert sha256(source.read_bytes()).hexdigest() == source_digest and not list(tmp_path.iterdir())


def test_arguments_pre_backend_and_pinned_provenance(fitted, tmp_path, monkeypatch):
    (a, a_pin), (b, b_pin), _, _ = fitted
    train_args = ("--profile", tmp_path / "not-created", "learn-live-offline", "--game", "moving",
                  "--variant", "mixed-v2", "--authorize", "--authorize-learning")
    cli(tmp_path, *train_args, "--moving-appearance", "stock", error="explicit")
    cli(tmp_path, *train_args, *SELECTED, error="explicit")
    cli(tmp_path, *train_args, *SELECTED, "--moving-appearance", "charcoal", error="invalid choice")
    cli(tmp_path, *train_args, *SELECTED, "--moving-appearance", "stock", "--game", "markers",
        error="restricted")
    assert not list(tmp_path.iterdir())
    cli(tmp_path, "play-moving-frozen-offline", "--snapshot", a, "--expected-sha256", a_pin, *SELECTED,
        "--moving-appearance", "stock", error="--authorize")
    cli(tmp_path, "play-moving-frozen-offline", "--snapshot", a, "--expected-sha256", a_pin,
        "--authorize", error="schema")
    cli(tmp_path, "play-moving-frozen-offline", "--snapshot", a, "--expected-sha256", a_pin,
        "--authorize", *SELECTED, error="explicit")
    play(tmp_path, b, a_pin, "sand", SAND_LAYOUTS[0], error="SHA-256")
    play(tmp_path, b, b_pin, "sand", 320000006, error="training band")

    def unexpected(*_, **__):
        pytest.fail("unselected or invalid snapshot reached simulator construction")

    monkeypatch.setattr(MovingPuzzle, "__init__", unexpected)
    with pytest.raises(ValueError, match="not qualified"):
        frozen.play(a, a_pin, authorize=True, moving_domain=APPEARANCE_DOMAIN, moving_appearance="sand")
    artifact = tmp_path / "recomputed.json"
    for transform in (
        lambda raw: raw["coverage"].append("steel"),
        lambda raw: raw["episodes"][0].update(appearance="sand"),
        lambda raw: raw["episodes"][0].update(ordinal=True),
        lambda raw: raw["episodes"][0].update(trials=1),
        lambda raw: raw["scope"].update(appearance_domain="other"),
        lambda raw: raw["rows"].pop(),
    ):
        raw = json.loads(b.read_bytes())
        transform(raw)
        data = canonical(raw).encode()
        artifact.write_bytes(data)
        with pytest.raises(ValueError, match="scope, or coverage"):
            frozen.play(artifact, sha256(data).hexdigest(), authorize=True,
                        moving_domain=APPEARANCE_DOMAIN, moving_appearance="stock")
    deep = b"[" * 10_000 + b"]" * 10_000
    artifact.write_bytes(deep)
    with pytest.raises(ValueError, match="bounded"):
        frozen.play(artifact, sha256(deep).hexdigest(), authorize=True,
                    moving_domain=APPEARANCE_DOMAIN, moving_appearance="stock")


@pytest.mark.parametrize(("statement", "error"), [
    ("UPDATE metadata SET value=zeroblob(8388608) WHERE key='environment'", "bound"),
    ("UPDATE live_learning_episodes SET seed=zeroblob(8388608) WHERE rowid=1", "episode shape"),
    ("UPDATE live_learning_trials SET reward=zeroblob(8388608) WHERE rowid=1", "trial shape"),
    ("UPDATE live_learning_trials SET context=context||CAST(zeroblob(8388608) AS TEXT) WHERE rowid=1", "trial shape"),
    ("UPDATE live_learning_trials SET rule=rule||CAST(zeroblob(8388608) AS TEXT) WHERE rowid=1", "trial shape"),
    ("UPDATE live_learning_cursor SET next_seed=CAST(zeroblob(8388608) AS TEXT)", "cursor"),
    ("UPDATE live_learning_trials SET context='private-field-data'||CAST(X'FF' AS TEXT) WHERE rowid=1", "ledger text"),
    ("UPDATE live_learning_trials SET rule='private-field-data'||CAST(X'FF' AS TEXT) WHERE rowid=1", "ledger text"),
    ("UPDATE live_learning_episodes SET session=CAST(X'FF'||substr(session,2) AS TEXT) WHERE rowid=1", "episode shape"),
    ("UPDATE moving_appearance_episodes_v1 SET batch=CAST(X'FF'||substr(batch,2) AS TEXT) WHERE seed=320000000", "ledger text"),
    ("UPDATE moving_appearance_episodes_v1 SET appearance=CAST(X'FF'||substr(appearance,2) AS TEXT) WHERE seed=320000000", "ledger text"),
    ("UPDATE moving_appearance_episodes_v1 SET session=NULL WHERE seed=320000000", "episode shape"),
    ("""UPDATE live_learning_episodes SET session=CAST(X'FF'||substr(session,2) AS TEXT) WHERE rowid=1;
          UPDATE moving_appearance_episodes_v1 SET session=CAST(X'FF'||substr(session,2) AS TEXT) WHERE seed=320000000""",
     "ledger text"),
])
def test_bad_sql_rows_are_bounded_clean_and_before_new_input(fitted, tmp_path, statement, error):
    _, _, retained, _ = fitted
    database = db_path(tmp_path)
    shutil.copyfile(db_path(retained), database)
    with closing(sqlite3.connect(database)) as db, db:
        db.executescript(statement)
    target = tmp_path / "not-written.json"
    # Freeze also imposes the inherited SQLite connection row limit, which
    # can reject an over-budget on-disk row before even the bounded selection.
    freeze_error = (error, "ledger database") if "8388608" in statement else error
    freeze(tmp_path, tmp_path, target, error=freeze_error)
    train(tmp_path, tmp_path, "stock", episodes=1, error=error)
    assert list(tmp_path.iterdir()) == [database]


def test_bounded_frame_hash_utf8_does_not_escape(fitted, tmp_path):
    _, _, retained, _ = fitted
    database = db_path(tmp_path)
    shutil.copyfile(db_path(retained), database)
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("UPDATE live_learning_trials SET before_hash=CAST(X'FF'||substr(before_hash,2) AS TEXT) WHERE rowid=1")
    with pytest.raises(ValueError, match="ledger text") as exc:
        ledger(tmp_path).training_frames()
    assert exc.value.__cause__ is None


def test_bad_frame_with_correct_top_left_never_commits(tmp_path, monkeypatch):
    observation = MovingPuzzle.observe

    def mixed(self):
        with Image.open(BytesIO(observation(self).png)) as image:
            colors = Image.new("RGB", image.size, APPEARANCES["sand"])
            # Replace precisely the stock background; leave original shapes intact.
            pixels = image.get_flattened_data() if hasattr(image, "get_flattened_data") else image.getdata()
            colors.putdata([APPEARANCES["sand"] if pixel == APPEARANCES["stock"] else pixel for pixel in pixels])
        colors.putpixel((0, 0), APPEARANCES["stock"])
        return Observation.from_image(colors)

    monkeypatch.setattr(MovingPuzzle, "observe", mixed)
    profile = Profile(tmp_path)
    with pytest.raises(ValueError, match="appearance"):
        run(profile, "moving", authorize=True, authorize_learning=True, variant="mixed-v2", episodes=1,
            moving_domain=APPEARANCE_DOMAIN, moving_appearance="stock")
    with closing(profile.connect()) as db:
        assert db.execute("SELECT COUNT(*) FROM live_learning_trials").fetchone() == (0,)
        assert db.execute("SELECT COUNT(*) FROM live_learning_episodes").fetchone() == (0,)
        assert db.execute("SELECT session FROM moving_appearance_episodes_v1").fetchall() == [(None,)]


def test_seed_edge_and_capacity_do_not_burn_cursor_or_recording(tmp_path):
    profile = Profile(tmp_path)
    initial = run(profile, "moving", authorize=True, authorize_learning=True, variant="mixed-v2", episodes=1,
                  moving_domain=APPEARANCE_DOMAIN, moving_appearance="stock", initial_seed=339999999)
    assert initial["episodes"][0]["seed"] == 339999999 and initial["episodes"][0]["committed"]
    directories = list((tmp_path / "sessions").iterdir())
    train(tmp_path, tmp_path, "stock", episodes=1, error="seed space exhausted")
    assert list((tmp_path / "sessions").iterdir()) == directories
    with closing(profile.connect()) as db:
        assert db.execute("SELECT next_seed FROM live_learning_cursor").fetchall() == [(340000000,)]
        assert db.execute("SELECT seed FROM moving_appearance_episodes_v1").fetchall() == [(339999999,)]
    capped = tmp_path / "capped"
    l = ledger(capped)
    with closing(l.profile.connect()) as db, db:
        db.execute("INSERT INTO live_learning_cursor VALUES (?,?)", (l.scope, 320001024))
        db.executemany("INSERT INTO moving_appearance_episodes_v1 VALUES (?,?,?,?,?,NULL)",
                       [(l.scope, 320000000+i, f"{i:032x}", 1, "stock") for i in range(scoped.TICKETS)])
    train(tmp_path, capped, "stock", episodes=1, error="capacity")
    with closing(l.profile.connect()) as db:
        assert db.execute("SELECT next_seed FROM live_learning_cursor").fetchall() == [(320001024,)]
        assert db.execute("SELECT count(*) FROM moving_appearance_episodes_v1").fetchall() == [(1024,)]
    assert not (capped / "sessions").exists()


def test_reservations_cas_and_rollback_on_db_failure(tmp_path, monkeypatch):
    l = ledger(tmp_path)
    a, b = "a" * 32, "b" * 32
    with ThreadPoolExecutor(max_workers=2) as workers:
        calls = [workers.submit(l.reserve, 2, batch=id, appearance=case)
                 for id, case in ((a, "stock"), (b, "sand"))]
        seeds = [f.result() for f in calls]
    assert set(seeds) == {320000000, 320000002}
    with closing(l.profile.connect()) as db:
        for batch, case, seed in ((b, "stock", seeds[0]), (a, "sand", seeds[0]), (a, "stock", seeds[1])):
            with pytest.raises(ValueError, match="reservation"):
                scoped.consume(db, seed, batch, 1, case, "c" * 32)
        assert db.execute("SELECT count(*) FROM moving_appearance_episodes_v1 WHERE session IS NULL").fetchone() == (4,)

    original = scoped.snapshot

    def reject_after_consume(db, **kwargs):
        if db.execute("SELECT 1 FROM moving_appearance_episodes_v1 WHERE session IS NOT NULL").fetchone():
            raise ValueError("fixture failure after consume")
        return original(db, **kwargs)

    monkeypatch.setattr(scoped, "snapshot", reject_after_consume)
    with pytest.raises(ValueError, match="after consume"):
        run(l.profile, "moving", authorize=True, authorize_learning=True, variant="mixed-v2", episodes=1,
            moving_domain=APPEARANCE_DOMAIN, moving_appearance="stock")
    with closing(l.profile.connect()) as db:
        assert db.execute("SELECT count(*) FROM live_learning_episodes").fetchone() == (0,)
        assert db.execute("SELECT count(*) FROM live_learning_trials").fetchone() == (0,)
        assert db.execute("SELECT count(*) FROM moving_appearance_episodes_v1 WHERE session IS NULL").fetchone() == (5,)


def _completed_pair(fitted):
    # Reuse the shape of one actual two-action trace; the filled database is
    # an artificial capacity fixture, not evidence that these other seeds ran.
    _, _, retained, _ = fitted
    with closing(sqlite3.connect(db_path(retained))) as db:
        reference = db.execute(
            "SELECT session FROM live_learning_episodes WHERE steps=2 ORDER BY seed LIMIT 1"
        ).fetchone()[0]
        return db.execute("""
            SELECT step,before_hash,after_hash,context,rule,action,reward,terminal
            FROM live_learning_trials WHERE session=? ORDER BY step
        """, (reference,)).fetchall()


def _fill_trial_capacity(db, pair, start, end):
    assert [row[0] for row in pair] == [0, 1]
    for i in range(start, end):
        seed = scoped.LOW_SEED + i
        sid, batch = f"{seed:032x}", f"{seed + 50000000:032x}"
        db.execute("INSERT INTO live_learning_episodes VALUES (?,?,?,2)", (scoped.SCOPE, sid, seed))
        db.executemany("INSERT INTO live_learning_trials VALUES (?,?,?,?,?,?,?,?,?)",
                       [(sid, *row) for row in pair])
        db.execute("INSERT INTO moving_appearance_episodes_v1 VALUES (?,?,?,1,'stock',?)",
                   (scoped.SCOPE, seed, batch, sid))
    db.execute("INSERT OR REPLACE INTO live_learning_cursor VALUES (?,?)", (scoped.SCOPE, scoped.LOW_SEED + end))


def _assert_full_scope_unspent(ledger):
    assert ledger.summary()["trials"] == scoped.MAX_ROWS == 256
    with closing(ledger.profile.connect()) as db:
        assert db.execute("SELECT next_seed FROM live_learning_cursor WHERE scope=?", (scoped.SCOPE,)).fetchall() == [
            (scoped.LOW_SEED + 128,)
        ]
        assert db.execute("""
            SELECT count(*), count(session) FROM moving_appearance_episodes_v1 WHERE scope=?
        """, (scoped.SCOPE,)).fetchone() == (128, 128)


def test_full_scope_public_train_refuses_before_reservation_and_legacy_still_works(fitted, tmp_path):
    selected = ledger(tmp_path)
    with closing(selected.profile.connect()) as db, db:
        _fill_trial_capacity(db, _completed_pair(fitted), 0, 128)
    _assert_full_scope_unspent(selected)
    train(tmp_path, tmp_path, "stock", episodes=1, error="committed trial capacity exhausted")
    assert not (tmp_path / "sessions").exists()
    _assert_full_scope_unspent(selected)
    legacy = cli(tmp_path, "--profile", tmp_path, "learn-live-offline", "--game", "moving",
                 "--variant", "mixed-v2", "--authorize", "--authorize-learning", "--seconds", 12,
                 "--max-actions", 32, "--episodes", 1)
    assert legacy["episodes"][0]["seed"] == scoped.LOW_SEED and legacy["episodes"][0]["committed"]
    assert "moving_domain" not in legacy
    _assert_full_scope_unspent(selected)


def test_post_reservation_trial_growth_rolls_back_evidence_but_retains_raw_recording(fitted, tmp_path):
    selected = ledger(tmp_path)
    pair = _completed_pair(fitted)
    with closing(selected.profile.connect()) as db, db:
        _fill_trial_capacity(db, pair, 0, 127)
        seed = scoped.LOW_SEED + 127
        sid, batch = f"{seed:032x}", f"{seed + 50000000:032x}"
        db.execute("INSERT INTO live_learning_episodes VALUES (?,?,?,1)", (scoped.SCOPE, sid, seed))
        db.execute("INSERT INTO live_learning_trials VALUES (?,?,?,?,?,?,?,?,?)", (sid, *pair[0]))
        db.execute("INSERT INTO moving_appearance_episodes_v1 VALUES (?,?,?,1,'stock',?)",
                   (scoped.SCOPE, seed, batch, sid))
        db.execute("UPDATE live_learning_cursor SET next_seed=? WHERE scope=?", (seed + 1, scoped.SCOPE))

    assert selected.summary()["trials"] == scoped.MAX_ROWS - 1
    train(tmp_path, tmp_path, "stock", episodes=1, error="episode shape or row budget")
    assert selected.summary()["trials"] == scoped.MAX_ROWS - 1
    with closing(selected.profile.connect()) as db:
        assert db.execute("SELECT next_seed FROM live_learning_cursor WHERE scope=?", (scoped.SCOPE,)).fetchall() == [
            (scoped.LOW_SEED + 129,)
        ]
        assert db.execute("SELECT seed FROM moving_appearance_episodes_v1 WHERE session IS NULL").fetchall() == [
            (scoped.LOW_SEED + 128,)
        ]
    recordings = list((tmp_path / "sessions").iterdir())
    assert len(recordings) == 1
    end = json.loads((recordings[0] / "events.jsonl").read_text().splitlines()[-1])
    assert end["event"] == "session_end" and end["steps"] == 2 and end["terminal"]


def test_reservation_rechecks_full_capacity_after_concurrent_commit(fitted, tmp_path, monkeypatch):
    selected = ledger(tmp_path)
    profile = selected.profile
    pair = _completed_pair(fitted)
    with closing(profile.connect()) as db, db:
        _fill_trial_capacity(db, pair, 0, 127)
    assert selected.summary()["trials"] == scoped.MAX_ROWS - 2
    passed_preflight, enter_reserve, attempted_lock = Event(), Event(), Event()
    thread_state = local()
    original_reserve, original_connect = LearningLedger.reserve, Profile.connect

    def wait_before_reserve(self, *args, **kwargs):
        passed_preflight.set()
        if not enter_reserve.wait(10):
            pytest.fail("fixture did not release the reserved writer")
        thread_state.reserving = True
        try:
            return original_reserve(self, *args, **kwargs)
        finally:
            thread_state.reserving = False

    def trace_reserve(self):
        db = original_connect(self)
        if getattr(thread_state, "reserving", False):
            def mark(statement):
                if statement == "BEGIN IMMEDIATE":
                    attempted_lock.set()
            db.set_trace_callback(mark)
        return db

    def unexpected(*_, **__):
        pytest.fail("full scoped capacity reached simulator construction")

    monkeypatch.setattr(LearningLedger, "reserve", wait_before_reserve)
    monkeypatch.setattr(Profile, "connect", trace_reserve)
    monkeypatch.setattr(MovingPuzzle, "__init__", unexpected)
    with ThreadPoolExecutor(max_workers=1) as worker:
        result = worker.submit(run, profile, "moving", authorize=True, authorize_learning=True,
                               variant="mixed-v2", episodes=1, moving_domain=APPEARANCE_DOMAIN,
                               moving_appearance="stock")
        try:
            assert passed_preflight.wait(10)
            with closing(profile.connect()) as writer, writer:
                writer.execute("BEGIN IMMEDIATE")
                _fill_trial_capacity(writer, pair, 127, 128)
                enter_reserve.set()
                assert attempted_lock.wait(10)
            with pytest.raises(ValueError, match="committed trial capacity exhausted"):
                result.result(timeout=10)
        finally:
            enter_reserve.set()
    _assert_full_scope_unspent(selected)
    assert not (tmp_path / "sessions").exists()


def test_legacy_bytes_are_stable_with_new_code(tmp_path):
    profile = tmp_path / "legacy"
    cli(tmp_path, "--profile", profile, "learn-live-offline", "--game", "moving", "--variant", "mixed-v2",
        "--authorize", "--authorize-learning", "--seconds", 12, "--max-actions", 64, "--episodes", 6)
    target = tmp_path / "legacy.json"
    report = cli(tmp_path, "--profile", profile, "freeze-moving-offline", "--output", target)
    expected = "b7553ff00f668f90041db1e763cb0cea0df7c52b6fcfe3aba536bacb4a8ffca0"
    assert report == dict(bytes=len(target.read_bytes()), sha256=expected, approval=False)
    assert sha256(target.read_bytes()).hexdigest() == expected
    assert json.loads(target.read_bytes())["schema_version"] == 1
    assert not db_path(profile).is_symlink()
    with closing(sqlite3.connect(db_path(profile))) as db:
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='moving_appearance_episodes_v1'").fetchone()


def compare_cli(home, incumbent, challenger, *, error=None):
    return cli(home, "compare-moving-frozen-offline", "--incumbent", incumbent[0],
               "--incumbent-sha256", incumbent[1], "--challenger", challenger[0],
               "--challenger-sha256", challenger[1], *SELECTED, "--authorize", error=error)


def test_scoped_comparison_forward_reverse_and_explicit_replay(fitted, tmp_path):
    a, b, retained, _ = fitted
    watched = [a[0], b[0], db_path(retained)]
    original = [p.read_bytes() for p in watched]
    result = compare_cli(tmp_path, a, b)
    assert result["new_coverage"] == ["sand"] and not result["lost_coverage"]
    assert result["policies"] == {"incumbent": {"coverage": ["stock"], "snapshot_sha256": a[1]},
                                   "challenger": {"coverage": ["sand", "stock"], "snapshot_sha256": b[1]}}
    assert result["seeds"] == list(range(731240200, 731240204))
    assert result["limits"] == dict(seconds=10, max_actions=16, max_age_ms=1000)
    assert not result["regressions"] and not result["same_coverage_gains"] and not result["incomplete"]
    assert {row["seed"] for row in result["new_coverage_goals"]} == set(result["seeds"])
    reverse = compare_cli(tmp_path, b, a)
    assert reverse["lost_coverage"] == ["sand"] and not reverse["new_coverage"] and not reverse["regressions"]
    assert not reverse["incomplete"] and not reverse["new_coverage_goals"]
    for row, rollback in zip(result["pairs"], reverse["pairs"], strict=True):
        assert (row["appearance"], row["seed"]) == (rollback["appearance"], rollback["seed"])
        assert row["incumbent"] == rollback["challenger"] and row["challenger"] == rollback["incumbent"]
        assert row["challenger"]["outcome"] == "goal" and row["challenger"]["actions"] == 2
        assert row["challenger"]["reasoning_requests"] == row["challenger"]["http_requests"] == 0
        if row["appearance"] == "stock":
            assert row["initial_frames_match"] is True and row["classification"] == "retained_goal"
            assert row["incumbent"] == row["challenger"]
        else:
            assert row["initial_frames_match"] is None and row["classification"] == "new_coverage_goal"
            assert rollback["classification"] == "lost_coverage"
            assert row["incumbent"] == dict(outcome="uncovered", reason="appearance_not_qualified", actions=0)
    # Explicitly choose the old pin again using ordinary Play; no comparison
    # creates or updates an active strategy. Recheck the stable trace identity.
    first = result["pairs"][0]
    replay = play(tmp_path, *a, "stock", first["seed"])
    assert sha256(canonical(replay["trace"]).encode()).hexdigest() == first["incumbent"]["trajectory_sha256"]
    play(tmp_path, *a, "sand", first["seed"], error="not qualified")
    assert all(result[field] is False for field in ("start_novelty_checked", "native_desktop", "network_authorized",
                                                       "recording_retained", "promotion"))
    assert [p.read_bytes() for p in watched] == original and not list(tmp_path.iterdir())


def test_same_coverage_with_nonmatching_rule_is_a_regression(fitted, tmp_path):
    a, _, _, _ = fitted
    raw = json.loads(a[0].read_bytes())
    # A fixture-only malformed *hypothesis*, not a malformed artifact: keep
    # both stage kinds structurally qualified but make the stock initial
    # click hypothesis point at a color absent in any actual owned start.
    changed_positive = 0
    for row in raw["rows"]:
        rule = json.loads(row[1])
        if rule["action"]["kind"] == "click" and rule["target"]["color"] == [7, 6, 1]:
            rule["target"]["color"] = [0, 0, 0]
            row[1] = canonical(rule)
            changed_positive += row[2] > 0
    assert changed_positive >= 2
    changed = tmp_path / "different-stock.json"
    data = canonical(raw).encode()
    changed.write_bytes(data)
    result = compare_cli(tmp_path, a, (changed, sha256(data).hexdigest()))
    assert not result["new_coverage"] and not result["lost_coverage"] and not result["incomplete"]
    assert result["regressions"] == [dict(appearance="stock", seed=seed) for seed in result["seeds"]]
    for row in result["pairs"]:
        if row["appearance"] == "stock":
            assert row["initial_frames_match"] is True and row["classification"] == "same_coverage_regressed"
            assert row["challenger"]["outcome"] == "abstained"
            assert row["challenger"]["reason"] == "no_qualified_rule" and row["challenger"]["actions"] == 0
        else:
            assert row["classification"] == "both_uncovered" and row["initial_frames_match"] is None
    assert list(tmp_path.iterdir()) == [changed]


def test_comparison_rejects_second_pin_before_constructing_simulator(fitted, tmp_path, monkeypatch):
    from cvplay.moving_frozen_comparison import compare

    a, b, _, _ = fitted
    raw = json.loads(b[0].read_bytes())
    raw["coverage"].append("charcoal")
    target = tmp_path / "invalid.json"
    data = canonical(raw).encode()
    target.write_bytes(data)

    def unexpected(*_, **__):
        pytest.fail("both v2 artifacts must be valid before constructing a simulator")

    monkeypatch.setattr(MovingPuzzle, "__init__", unexpected)
    with pytest.raises(ValueError, match="authorization required"):
        compare(*a, *b, moving_domain=APPEARANCE_DOMAIN)
    with pytest.raises(ValueError, match="scope, or coverage"):
        compare(*a, target, sha256(data).hexdigest(), moving_domain=APPEARANCE_DOMAIN, authorize=True)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        compare(*a, b[0], "0" * 64, moving_domain=APPEARANCE_DOMAIN, authorize=True)
    with pytest.raises(ValueError, match="two distinct"):
        compare(*a, *a, moving_domain=APPEARANCE_DOMAIN, authorize=True)
    args = ("compare-moving-frozen-offline", "--incumbent", a[0], "--incumbent-sha256", a[1],
            "--challenger", b[0], "--challenger-sha256", b[1], *SELECTED)
    cli(tmp_path, *args, error="--authorize")
    cli(tmp_path, "--profile", tmp_path / "not-created", *args, "--authorize", error="not a profile")
    compare_cli(tmp_path, a, (target, sha256(data).hexdigest()), error="scope, or coverage")
    assert list(tmp_path.iterdir()) == [target]


def test_comparison_budget_cutoffs_are_incomplete_not_regressions(fitted, monkeypatch):
    from cvplay import moving_frozen_comparison as comparison

    a, b, _, _ = fitted
    monkeypatch.setattr(frozen, "PLAY_MAX_ACTIONS", 1)
    monkeypatch.setattr(comparison, "PLAY_MAX_ACTIONS", 1)
    result = comparison.compare(*a, *b, moving_domain=APPEARANCE_DOMAIN, authorize=True)
    assert len(result["incomplete"]) == len(result["pairs"]) == 8
    assert not result["regressions"] and not result["new_coverage_goals"]
    for row in result["pairs"]:
        assert row["classification"] == "incomplete"
        assert row["challenger"]["outcome"] == "incomplete" and row["challenger"]["reason"] == "budget"
        assert row["challenger"]["actions"] == result["limits"]["max_actions"] == 1


def test_comparison_refuses_mismatched_actual_starts(fitted, monkeypatch):
    from cvplay import moving_frozen_comparison as comparison

    a, b, _, _ = fitted
    actual = comparison._play_validated_rows

    def different_initial(*args, **kw):
        rows = actual(*args, **kw)
        if args[1] == b[1]:
            rows["initial_frame"] = "0" * 64
        return rows

    monkeypatch.setattr(comparison, "_play_validated_rows", different_initial)
    with pytest.raises(ValueError, match="paired initial frames differ"):
        comparison.compare(*a, *b, moving_domain=APPEARANCE_DOMAIN, authorize=True)
