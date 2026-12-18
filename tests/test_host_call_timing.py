"""Portable actual scheduler + recording tests using a deterministic host clock."""

from dataclasses import replace
import json
import threading

from PIL import Image, ImageDraw
import pytest

from cvplay import capture_stream, cli, core, hybrid, native_hybrid, session_telemetry, storage, windows
from cvplay.actions import ActionCapabilities
from cvplay.discovery_evidence import _read_recording
from cvplay.host_call_timing import CLOCK, MAX_US, brackets, validate_brackets
from cvplay.temporal import analyze_temporal
from cvplay.visual_exploration import VisualExplorer


class Clock:
    ticks = 1_000_000_000

    def monotonic(self):
        return self.ticks / 1_000_000

    def time(self):
        # Deliberately unrelated wall clock; only session_start can use it.
        return 365_000_000

    def sleep(self, seconds):
        self.ticks += max(1, round(seconds * 1_000_000)) if seconds > 0 else 0


CAPS = ActionCapabilities(("a",))
IDENTITY = (12, 34)


@pytest.fixture
def native(monkeypatch, tmp_path):
    clock = Clock()
    for module in (capture_stream, cli, core, hybrid, native_hybrid, session_telemetry, storage):
        monkeypatch.setattr(module, "time", clock)

    class Monitor:
        stop_file = tmp_path / "mock-stop"

        def __init__(self, timeout_ms):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def pulse(self):
            pass

        def stopped(self):
            return self.stop_file.exists()

        def request_stop(self):
            self.stop_file.touch()

    class Game:
        last = None
        changed_recapture = False
        moved_post = False
        late = False
        dispatch_fails = False
        post_capture_fails = False
        stop = None

        def __init__(self, hwnd, keys, *, extended, buttons, stop_file, expected_identity, external_stop=None):
            assert hwnd == 1 and expected_identity == IDENTITY
            assert stop_file == Monitor.stop_file
            assert external_stop is None or isinstance(external_stop, threading.Event)
            self.allowed_keys = keys
            self.action_capabilities = ActionCapabilities(keys, extended, buttons)
            self.calls = []
            self.actions = 0
            self.closed = False
            self.captures = 0
            Game.last = self

        def observe(self):
            self.captures += 1
            start = clock.ticks
            clock.sleep(.010)
            marker = clock.monotonic()  # native-like marker differs from outer call boundaries
            clock.sleep(.008)
            if self.actions and self.post_capture_fails:
                raise RuntimeError("Capture ended before result")
            image = Image.new("RGB", (40, 30))
            x = 20 if self.actions or self.changed_recapture and self.captures % 2 == 0 else 0
            ImageDraw.Draw(image).rectangle((x, 0, x+9, 9), fill="red")
            left = 1 if self.actions and self.moved_post else 0
            self.calls.append(("observe", start, clock.ticks))
            return replace(core.Observation.from_image(image), captured_at=marker, geometry=(left, 0, 40+left, 30))

        def act(self, action):
            assert action == core.Action("a")
            start = clock.ticks
            clock.sleep(.550 if self.late else .071)
            self.calls.append(("act", start, clock.ticks))
            if self.dispatch_fails:
                raise RuntimeError("Dispatch ended before result")
            self.actions += 1
            if self.stop is not None:
                self.stop.set()
            return core.Outcome()

        def close(self):
            self.closed = True

    monkeypatch.setattr(native_hybrid, "Watchdog", Monitor)
    monkeypatch.setattr(native_hybrid, "supported", lambda: True)
    monkeypatch.setattr(windows, "window_identity", lambda hwnd: IDENTITY)
    monkeypatch.setattr(windows, "WindowsGame", Game)
    root = tmp_path / "profile"

    def run(*, enabled=True, **kwargs):
        options = dict(goal="fixture", authorize=True, expected_identity=IDENTITY,
                       local_policy=VisualExplorer(CAPS, adaptive=True), max_requests=0,
                       max_actions=1, seconds=2, settle_ms=90, record_host_call_timing=enabled)
        options.update(kwargs)
        return native_hybrid.run_native_hybrid(storage.Profile(root), 1, CAPS, (), **options)

    return root, clock, Game, run


def _events(root, session=None):
    if session is None:
        session, = (root / "sessions").iterdir()
    else:
        session = root / "sessions" / session
    log = session / "events.jsonl"
    return log, [json.loads(row) for row in log.read_text().splitlines()]


def _event(events, kind):
    row, = (row for row in events if row["event"] == kind)
    return row


def test_cli_opt_in_writes_only_real_call_intervals_and_preserves_index_pins(native, monkeypatch, capsys):
    root, clock, game, run = native
    original = storage.Recording.frame
    io_delay = [0.]

    def slow_frame(self, obs):
        result = original(self, obs)
        clock.sleep(io_delay[0])
        return result

    monkeypatch.setattr(storage.Recording, "frame", slow_frame)
    logs = []
    calls = []
    timed = []
    for delay, opt_in in ((0., False), (0., True), (.190, True)):
        io_delay[0] = delay
        process_start = clock.ticks
        cli.main(["--profile", str(root), "visual-explore-live", "--target", "1",
                  "--keys", "a", "--max-actions", "1", "--seconds", "2", "--settle-ms", "90",
                  "--authorize"] + (["--record-host-call-timing"] if opt_in else []))
        out = capsys.readouterr().out
        session = json.loads(out[out.index("{"):])["session"]
        log, events = _events(root, session)
        assert _event(events,"session_start")["utc"] == 365_000_000
        req, result = _event(events, "action_request"), _event(events, "action_result")
        logs.append(result["elapsed"]-req["elapsed"])
        current = game.last
        assert current.closed and current.actions == 1
        assert [x[0] for x in current.calls] == ["observe", "observe", "act", "observe"]
        calls.append([end-begin for _,begin,end in current.calls])
        if not opt_in:
            assert all(not {"host_call_clock", "host_call_intervals_us", "host_call_timing_eligible"} & row.keys()
                       for row in events)
            assert "host_call_timing" not in analyze_temporal(root, session)
            continue

        assert _event(events,"configuration")["host_call_clock"] == CLOCK
        assert _event(events,"session_end")["host_call_timing_eligible"] is True
        assert [row["event"] for row in events if "host_call_intervals_us" in row] == ["action_result"]
        intervals = result["host_call_intervals_us"]
        # The 5 s focus countdown precedes scheduler start. Each bracket uses
        # that scheduler-relative offset, not the native grab-marker or log time.
        for key, (_, rank_begin, rank_end) in zip(("recapture","dispatch","post_capture"),current.calls[1:]):
            assert intervals[key] == pytest.approx((rank_begin-process_start-5_000_000,
                                                   rank_end-process_start-5_000_000), abs=1)
        timed.append([b-a for a,b in intervals.values()])
        before = log.read_bytes()
        cli.main(["--profile",str(root),"temporal-analyze",session])
        report = json.loads(capsys.readouterr().out)
        assert log.read_bytes() == before
        assert report["host_call_timing"] == dict(clock=CLOCK, timed_transitions=1,
            status="available", clock_attested=False, presentation_timing_verified=False,
            game_delivery_verified=False, causal=False)
        row, = report["transitions"]
        assert row["host_call_intervals_us"] == intervals
        assert row["dispatch_return_to_post_entry_us"] == pytest.approx(90_000, abs=1)
        assert row["pre_return_to_dispatch_entry_us"] == pytest.approx(round(delay*1_000_000), abs=1)
        # Re-parsing the same raw v1 recording with/without this optional
        # metadata must not change its canonical discovery evidence.
        indexed, _ = _read_recording(root, session, "test")
        for event in events:
            event.pop("host_call_clock", None)
            event.pop("host_call_intervals_us", None)
            event.pop("host_call_timing_eligible", None)
        log.write_text("".join(json.dumps(event)+"\n" for event in events))
        legacy, _ = _read_recording(root, session, "test")
        assert storage.canonical(indexed) == storage.canonical(legacy)
        log.write_bytes(before)

    assert calls == [[18_000,18_000,71_000,18_000]] * 3
    assert logs == pytest.approx([.179,.179,.369], abs=2e-6)
    assert timed[0] == pytest.approx(timed[1], abs=2)


@pytest.mark.parametrize("reason", ["late", "moved_post", "stop"])
def test_after_dispatch_ineligible_pair_keeps_ordinary_result_but_no_timing(native, reason):
    root, _, game, run = native
    kwargs = {}
    if reason == "late":
        game.late = True
        kwargs.update(seconds=.3, settle_ms=0)
    elif reason == "moved_post":
        game.moved_post = True
    else:
        game.stop = threading.Event()
        kwargs["stop_event"] = game.stop
    stats = run(**kwargs)
    assert game.last.actions == 1 and len(game.last.calls) == 4 and game.last.closed
    _, events = _events(root, stats["session"])
    assert "host_call_intervals_us" not in _event(events, "action_result")
    assert analyze_temporal(root, stats["session"])["host_call_timing"]["status"] == "unavailable"


@pytest.mark.parametrize("condition", ["dispatch_fails", "post_capture_fails", "late_request", "cancel_request"])
def test_exceptions_and_refusals_never_publish_host_timing(native, monkeypatch, condition):
    root, clock, game, run = native
    kwargs = {}
    if condition in ("dispatch_fails", "post_capture_fails"):
        setattr(game, condition, True)
        expected = RuntimeError
    else:
        expected = hybrid.DispatchInterrupted
        stop = threading.Event()
        kwargs.update(stop_event=stop)
        original = storage.Recording.event

        def after_request(self, kind, **fields):
            original(self, kind, **fields)
            if kind == "action_request":
                if condition == "late_request":
                    clock.sleep(.600)
                else:
                    stop.set()

        monkeypatch.setattr(storage.Recording,"event",after_request)
    with pytest.raises(expected):
        run(**kwargs)
    log, events = _events(root)
    assert game.last.actions == (1 if condition == "post_capture_fails" else 0) and game.last.closed
    assert events[-1]["event"] == "session_error"
    assert not any("host_call_intervals_us" in row for row in events)
    assert analyze_temporal(root, log.parent.name)["host_call_timing"]["timed_transitions"] == 0


@pytest.mark.parametrize("condition", ["abstain", "changed_recapture"])
def test_no_timing_for_abstention_or_mismatched_recapture(native, monkeypatch, condition):
    root, _, game, run = native
    if condition == "abstain":
        monkeypatch.setattr(VisualExplorer, "propose", lambda *_: None)
    else:
        game.changed_recapture = True
    stats = run(seconds=.1)
    assert game.last.actions == 0 and game.last.closed
    if condition == "changed_recapture":
        assert stats["stale_skips"] > 0
    _, events = _events(root, stats["session"])
    assert not any(row["event"].startswith("action_") for row in events)
    assert analyze_temporal(root, stats["session"])["host_call_timing"]["status"] == "unavailable"


@pytest.mark.parametrize("bad", [
    {"authorize": False}, {"preview_only": True}, {"paired_control_probe": object()},
    {"workflow": "dashboard"}, {"session_mode": "play"}, {"record_host_call_timing": 1},
])
def test_timing_does_not_widen_scope(native, bad):
    root, _, game, run = native
    with pytest.raises(ValueError):
        run(**bad)
    assert game.last is None and not (root/"sessions").exists()


@pytest.mark.parametrize("bad", [
    None, {"recapture": [0,1]}, {"recapture": [0,1], "dispatch": [1,2], "post_capture": [2,3], "extra": []},
    {"recapture": [False,1], "dispatch": [1,2], "post_capture": [2,3]},
    {"recapture": [0,1], "dispatch": [1,2], "post_capture": [2,MAX_US+1]},
    {"recapture": [1,2], "dispatch": [1,3], "post_capture": [3,4]},
])
def test_malformed_persisted_brackets_fail_closed(native, bad):
    root, _, _, run = native
    stats=run()
    log, events = _events(root, stats["session"])
    _event(events,"action_result")["host_call_intervals_us"] = bad
    log.write_text("".join(json.dumps(event)+"\n" for event in events))
    with pytest.raises(ValueError,match="^Invalid host-call timing$"):
        analyze_temporal(root, stats["session"])


def test_backward_and_late_clock_samples_cannot_make_any_timing():
    assert brackets({"recapture": (0.,.01), "dispatch": (.009,.03), "post_capture": (.05,.06)},0,.1) is None
    assert brackets({"recapture": (0.,.01), "dispatch": (.01,.03), "post_capture": (.05,.11)},0,.1) is None
    same = {key: [0,0] for key in ("recapture","dispatch","post_capture")}
    assert validate_brackets(same) == same


def test_reader_rejects_brackets_beyond_recorded_budget(native):
    root, _, _, run = native
    stats = run(seconds=2)
    log, events = _events(root, stats["session"])
    _event(events, "action_result")["host_call_intervals_us"]["post_capture"][1] = 2_000_001
    log.write_text("".join(json.dumps(event)+"\n" for event in events))
    with pytest.raises(ValueError,match="^Invalid host-call timing$"):
        analyze_temporal(root, stats["session"])


def test_reader_withholds_before_terminal_cancel_or_missing_end(native):
    root, _, _, run = native
    stats = run()
    log, events = _events(root, stats["session"])
    assert _event(events, "action_result")["host_call_intervals_us"]
    _event(events,"session_end")["stop"] = "cancelled"
    for altered in (events, events[:-1]):
        log.write_text("".join(json.dumps(event)+"\n" for event in altered))
        report = analyze_temporal(root, stats["session"])
        assert report["host_call_timing"]["timed_transitions"] == 0
        row, = report["transitions"]
        assert "host_call_intervals_us" not in row


def test_reader_refuses_unordered_steps_even_if_each_host_bracket_valid(native):
    root, _, _, run = native
    stats = run(max_actions=2)
    log, events = _events(root, stats["session"])
    first, second = [row for row in events if row["event"] == "action_result"]
    second["host_call_intervals_us"] = first["host_call_intervals_us"]
    log.write_text("".join(json.dumps(event)+"\n" for event in events))
    with pytest.raises(ValueError,match="^Invalid host-call timing$"):
        analyze_temporal(root, stats["session"])


def test_cli_timing_opt_in_does_not_override_changed_window_identity(native, monkeypatch, capsys):
    root, _, game, _ = native
    identities = iter((IDENTITY, (13, 35)))
    monkeypatch.setattr(windows, "window_identity", lambda hwnd: next(identities))
    with pytest.raises(SystemExit) as exc:
        cli.main(["--profile", str(root), "visual-explore-live", "--target", "1",
                  "--keys", "a", "--max-actions", "1", "--authorize", "--record-host-call-timing"])
    assert exc.value.code == 2 and "Authorized window identity changed" in capsys.readouterr().err
    assert game.last is None and not (root/"sessions").exists()


@pytest.mark.parametrize("event", ["action_result", "visual_effect"])
def test_external_stop_during_recording_cannot_expose_already_recorded_timing(native, monkeypatch, event):
    root, _, game, run = native
    stop = threading.Event()
    original = storage.Recording.event

    def set_stop_during_append(self, kind, **fields):
        if kind == event:
            stop.set()
        original(self, kind, **fields)

    monkeypatch.setattr(storage.Recording, "event", set_stop_during_append)
    stats = run(stop_event=stop, settle_ms=0)
    # Legacy scheduler can leave through the action budget without polling the
    # last external stop. Timing eligibility, not input or stop text, changes.
    assert stats["stop"] == "action budget" and not stats["watchdog_stop"]
    assert game.last.actions == 1 and len(game.last.calls) == 4 and game.last.closed
    _, events = _events(root, stats["session"])
    assert _event(events, "action_result")["host_call_intervals_us"]
    assert _event(events, "session_end")["host_call_timing_eligible"] is False
    assert analyze_temporal(root, stats["session"])["host_call_timing"]["timed_transitions"] == 0


def test_pre_cleanup_watchdog_stop_cannot_expose_already_recorded_timing(native, monkeypatch):
    root, _, game, run = native
    original = storage.Recording.event

    def set_watchdog_sentinel_after_result(self, kind, **fields):
        original(self, kind, **fields)
        if kind == "action_result":
            native_hybrid.Watchdog.stop_file.touch()

    monkeypatch.setattr(storage.Recording, "event", set_watchdog_sentinel_after_result)
    stats = run(settle_ms=0)
    assert stats["stop"] == "action budget" and stats["watchdog_stop"]
    assert game.last.actions == 1 and len(game.last.calls) == 4
    _, events = _events(root, stats["session"])
    assert _event(events, "action_result")["host_call_intervals_us"]
    assert _event(events, "session_end")["host_call_timing_eligible"] is False
    assert analyze_temporal(root, stats["session"])["host_call_timing"]["status"] == "unavailable"


@pytest.mark.parametrize("marker", [None, 1, "true", {}])
def test_malformed_completion_marker_refused(native, marker):
    root, _, _, run = native
    stats = run()
    log, events = _events(root, stats["session"])
    _event(events, "session_end")["host_call_timing_eligible"] = marker
    log.write_text("".join(json.dumps(event)+"\n" for event in events))
    with pytest.raises(ValueError,match="^Invalid host-call timing$"):
        analyze_temporal(root, stats["session"])


def test_missing_or_misplaced_or_duplicate_completion_marker_cannot_expose_timing(native):
    root, _, _, run = native
    stats = run()
    log, events = _events(root, stats["session"])
    del _event(events, "session_end")["host_call_timing_eligible"]
    log.write_text("".join(json.dumps(event)+"\n" for event in events))
    assert analyze_temporal(root, stats["session"])["host_call_timing"]["status"] == "unavailable"

    _event(events, "action_result")["host_call_timing_eligible"] = True
    log.write_text("".join(json.dumps(event)+"\n" for event in events))
    with pytest.raises(ValueError,match="^Invalid host-call timing$"):
        analyze_temporal(root, stats["session"])

    del _event(events, "action_result")["host_call_timing_eligible"]
    log.write_text("".join(json.dumps(event)+"\n" for event in events[:-1])
                   +json.dumps(events[-1])[:-1]+', "host_call_timing_eligible": false, '
                   +'"host_call_timing_eligible": true}\n')
    with pytest.raises(ValueError,match="^Invalid host-call timing$"):
        analyze_temporal(root, stats["session"])


def test_eligible_marker_requires_native_stop_fields_of_expected_types(native):
    root, _, _, run = native
    stats = run()
    log, events = _events(root, stats["session"])
    _event(events, "session_end")["watchdog_stop"] = "true"
    log.write_text("".join(json.dumps(event)+"\n" for event in events))
    with pytest.raises(ValueError,match="^Invalid host-call timing$"):
        analyze_temporal(root, stats["session"])
