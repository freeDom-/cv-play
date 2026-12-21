from contextlib import ExitStack, closing
from hashlib import sha256
from io import BytesIO
import json
import shutil
import sqlite3
import subprocess
import sys

from PIL import Image, PngImagePlugin
import pytest

from cvplay import discovery_clip as clip, discovery_route_qualification as fixture
from cvplay.actions import action_dict
from cvplay.core import Observation
from cvplay.discovery_clip_history import ClipHistory
from cvplay.discovery_evidence import import_recording
from cvplay.discovery_states import index_session
from cvplay.storage import Profile, Recording


def _record(root, color, idle=False, *, game=fixture._GAME, alpha=False):
    rec = Recording(root)
    env = fixture._QualificationGame(fixture._FIXTURE_OWNER, flash=color)
    geo = dict(geometry=fixture._GEOMETRY)

    def see():
        obs = env.observe()
        return Observation(_reencode(obs.png, alpha=True), obs.captured_at, obs.geometry) if alpha else obs

    try:
        rec.event("session_context", environment=fixture._EVIDENCE_FORMAT_ENV, mode="explore")
        rec.event("configuration", mode="hybrid", action_capabilities=fixture._CAPS.describe())
        start = see()
        rec.event("initial_observation", frame=rec.frame(start), **geo)
        actions = ((fixture._IDLE,) if idle else ()) + fixture._ACTIONS
        for step, action in enumerate(actions):
            rec.event("action_request", step=step, key=action.key, action=action_dict(action),
                      before=rec.frame(see()), **geo)
            out = env.act(action)
            after = see()
            rec.event("action_result", step=step, after=rec.frame(after), terminal=out.terminal, **geo)
            if action == fixture._TAP:
                flash, ready = after, see()
                rec.event("temporal_sample", step=step, frame=rec.frame(ready), **geo)
        assert tuple(a for _, a in env._delivered) == actions and out.terminal
        rec.event("session_end", steps=len(actions), stop="terminal", terminal=True)
    finally:
        env.close()
    assert import_recording(root, rec.id, game)["status"] == "imported"
    pin = index_session(root, rec.id)["evidence_sha256"]
    return rec.id, f"{rec.id}:{pin}", (start, flash, ready)


def _reencode(png, *, alpha=False):
    with Image.open(BytesIO(png)) as image, BytesIO() as data:
        if alpha:
            with image.convert("RGBA") as rgba:
                rgba.putalpha(128)
                rgba.save(data, format="PNG")
        else:
            meta = PngImagePlugin.PngInfo()
            meta.add_text("test-only", "Different encoded bytes, same RGB")
            image.save(data, format="PNG", pnginfo=meta)
        return data.getvalue()


@pytest.fixture
def owned(tmp_path):
    if not clip._SECURE_OPEN:
        pytest.skip("Requires descriptor-relative no-follow opens")
    profile = tmp_path / "profile"
    Profile(profile).bind_environment(fixture._EVIDENCE_FORMAT_ENV)
    a, b = _record(profile, "red"), _record(profile, "orange", True)
    competing = _record(profile, "red", True)
    other = _record(profile, "pink", game="other-owned-route")
    assert a[2][-1].png == b[2][-1].png == competing[2][-1].png
    return profile, a, b, competing, other


def _input(path, frames, mode="manifest", times=None):
    path.mkdir()
    if mode == "apng":
        with ExitStack() as files:
            first, *rest = [files.enter_context(Image.open(BytesIO(png))) for png in frames]
            first.save(path/"clip.png", save_all=True, append_images=rest, duration=70, loop=0, disposal=0, blend=0)
        return path/"clip.png"
    samples = []
    for i, png in enumerate(frames):
        name = f"frame-{i+1:03}.png"
        (path/name).write_bytes(png)
        samples.append({"file":name})
        if times is not None:
            samples[-1]["offset_ms"] = times[i]
    if mode == "numbered":
        return path
    (path/"manifest.json").write_text(json.dumps(dict(schema_version=1, source="video_keyframes", samples=samples)))
    return path/"manifest.json"


def _selection(p, *sources):
    return ClipHistory(p / "sessions", tuple(source[1] for source in sources))


@pytest.mark.parametrize("mode", ["manifest", "numbered", "apng"])
def test_context_uses_actual_prior_rgb_not_current_pixels_or_png_encoding(owned, tmp_path, mode):
    if mode == "numbered" and not clip._SECURE_SCAN:
        pytest.skip("Requires descriptor-relative scan")
    p, a, b, competing, _ = owned
    check = _selection(p, a, b)
    replay = {"manifest":clip.replay_clip, "numbered":clip.replay_numbered_frames, "apng":clip.replay_apng}[mode]
    before = sha256((p/"knowledge.sqlite3").read_bytes()).digest()
    files, hits = [], []
    for i, source in enumerate((a,b)):
        path = _input(tmp_path/f"clip-{i}", [obs.png for obs in source[2][-2:]], mode)
        files.append(path)
        vanilla = replay(p,a[0],path)
        assert vanilla["samples"][-1]["candidate"]["status"] == "ambiguous"
        view = replay(p,a[0],path,history=check)
        result = view.pop("historical_candidates")
        assert view == vanilla
        assert result["status"] == "unique_in_selected_references"
        assert not any(result[k] for k in ("globally_exhaustive","capture_verified","freshness_verified","action_alignment"))
        assert len(result["candidates"]) == 1
        ready = source[2][-1]
        assert result["candidates"][0]["sha256"] == ready.digest
        if mode == "apng":
            assert vanilla["samples"][-1]["sha256"] != ready.digest
        hits.extend(result["candidates"])
    assert hits[0]["context"] != hits[1]["context"]
    conflict = replay(p,a[0],files[0],history=_selection(p,competing,b,a))["historical_candidates"]
    assert conflict["status"] == "ambiguous_in_selected_references"
    assert len({c["context"] for c in conflict["candidates"]}) == 2
    # Orange and the competing red source have the same *action* context,
    # even though their visual windows differ. Do not invent a third context.
    assert conflict["candidates"] == sorted(hits, key=lambda match: match["context"])
    assert all(c["sha256"] == a[2][-1].digest for c in conflict["candidates"])
    assert sha256((p/"knowledge.sqlite3").read_bytes()).digest() == before


def test_history_stops_on_missing_order_duplicate_or_unsupported_rgb(owned,tmp_path):
    p,a,b,_,foreign = owned
    check = _selection(p,a,b)
    start,flash,ready = a[2]
    for i, seq in enumerate(((start,ready),(ready,flash),(foreign[2][1],ready))):
        path = _input(tmp_path/f"wrong-{i}", [o.png for o in seq])
        assert clip.replay_clip(p,a[0],path,history=check)["historical_candidates"]["candidates"] == []
    bad = [([flash.png,ready.png],[0,0],"strictly increase"),
           ([ready.png],None,"exactly two"),
           ([start.png,flash.png,ready.png],None,"exactly two"),
           ([ready.png,_reencode(ready.png)],None,"different opaque"),
           ([flash.png,_reencode(ready.png,alpha=True)],None,"different opaque")]
    for i,(frames,offsets,error) in enumerate(bad):
        path = _input(tmp_path/f"bad-{i}",frames,times=offsets)
        with pytest.raises(ValueError,match=error):
            clip.replay_clip(p,a[0],path,history=check)
    unsupported = _record(p,"orange",True,alpha=True)
    path = _input(tmp_path/"normal",[flash.png,ready.png])
    with pytest.raises(ValueError,match="cannot be compared as opaque"):
        clip.replay_clip(p,a[0],path,history=_selection(p,a,unsupported))


def test_history_never_drops_unusable_competitors_or_reads_unpinned_paths(owned,tmp_path,monkeypatch):
    from cvplay import discovery_candidate_raw, discovery_clip_history
    p,a,b,competing,foreign = owned
    path = _input(tmp_path/"normal",[o.png for o in a[2][-2:]])
    with pytest.raises(ValueError,match="different discovery scope"):
        clip.replay_clip(p,a[0],path,history=_selection(p,a,foreign))
    with pytest.raises(ValueError,match="distinct"):
        _selection(p,a,a)
    with pytest.raises(ValueError,match="expected evidence"):
        clip.replay_clip(p,a[0],path,history=ClipHistory(p/"sessions",(b[0]+":"+"0"*64,)))
    copied = tmp_path/"separately-pinned"
    shutil.copytree(p/"sessions",copied)
    selection = ClipHistory(copied,(a[1],b[1]))
    report = clip.replay_clip(p,a[0],path,history=selection)["historical_candidates"]
    assert not report["capture_verified"] and not report["freshness_verified"]
    (copied/b[0]/f"{b[2][-1].digest}.png").write_bytes(a[2][0].png)
    with pytest.raises(ValueError,match="hash mismatch"):
        clip.replay_clip(p,a[0],path,history=selection)
    link = tmp_path/"symlink-tree"
    link.symlink_to(copied,target_is_directory=True)
    with pytest.raises(OSError):
        clip.replay_clip(p,a[0],path,history=ClipHistory(link,(a[1],)))
    with monkeypatch.context() as m:
        m.setattr(discovery_candidate_raw,"MAX_RAW_REFS",1)
        with pytest.raises(ValueError,match="aggregate verification budget"):
            clip.replay_clip(p,a[0],path,history=_selection(p,a,b))
    with monkeypatch.context() as m:
        m.setattr(discovery_clip_history,"MAX_MATCHES",1)
        with pytest.raises(ValueError,match="candidate budget"):
            clip.replay_clip(p,a[0],path,history=_selection(p,a,competing))
    match = report["candidates"][0]
    with closing(sqlite3.connect(p/"knowledge.sqlite3")) as db,db:
        db.execute("DELETE FROM discovery_state_v1 WHERE exact=? AND context=?", (match["sha256"],match["context"]))
    with pytest.raises(ValueError,match="missing from the index"):
        clip.replay_clip(p,a[0],path,history=_selection(p,a,b))


def test_cli_paired_flags_and_no_partial_output(owned,tmp_path):
    p,a,b,_,_ = owned
    path = _input(tmp_path/"normal",[obs.png for obs in a[2][-2:]],times=[0,50])
    cmd = [sys.executable,"-m","cvplay.discovery_clip","--profile",str(p),"--session",a[0],str(path)]
    ref, raw = ["--history-reference",a[1]], ["--raw-recordings-root",str(p/"sessions")]
    good = subprocess.run([*cmd,*ref,*raw,"--history-reference",b[1]],capture_output=True,text=True,check=True)
    result = json.loads(good.stdout)
    assert result["historical_candidates"]["status"]=="unique_in_selected_references"
    assert result["clock"]=="user_supplied_relative_ms" and not result["historical_candidates"]["freshness_verified"]
    for args in (ref,raw,[*raw,"--history-reference",a[0]+":"+"0"*64]):
        failed = subprocess.run([*cmd,*args],capture_output=True,text=True)
        assert failed.returncode==2 and not failed.stdout


def test_history_checks_environment_without_projecting_oversized_value(owned,tmp_path,monkeypatch):
    from cvplay import discovery_clip_history
    p,a,b,_,_ = owned
    path = _input(tmp_path/"normal", [obs.png for obs in a[2][-2:]])
    oversized = 8 * 1024 * 1024
    with closing(sqlite3.connect(p/"knowledge.sqlite3")) as db,db:
        db.execute("UPDATE metadata SET value=zeroblob(?) WHERE key='environment'", (oversized,))
        assert db.execute("SELECT typeof(value),length(value) FROM metadata WHERE key='environment'").fetchone()==(
            "blob", oversized)
    materialized = []
    original = clip._connect

    def connection(*args, **kwargs):
        db = original(*args, **kwargs)

        def observe_row(cursor, row):
            if cursor.description:
                materialized.extend(row)
            return row

        db.row_factory = observe_row
        return db

    def refuse_raw(*args, **kwargs):
        pytest.fail("A bad profile binding must not open the raw reference tree")

    monkeypatch.setattr(clip,"_connect",connection)
    monkeypatch.setattr(discovery_clip_history,"pinned_recordings_root",refuse_raw)
    with pytest.raises(ValueError,match="different profile binding"):
        clip.replay_clip(p,a[0],path,history=_selection(p,a,b))
    assert materialized
    assert all(not isinstance(value,(bytes,str)) or len(value)<oversized for value in materialized)


@pytest.mark.parametrize("kind", ["deep_reference","deep_selector","noncanonical","shape","utf8","oversized"])
def test_malformed_pinned_history_returns_cli_error_without_partial_output(owned,tmp_path,kind):
    p,a,b,_,_ = owned
    path = _input(tmp_path/"normal", [obs.png for obs in a[2][-2:]])
    session = a[0] if kind=="deep_selector" else b[0]
    with closing(sqlite3.connect(p/"knowledge.sqlite3")) as db,db:
        old, = db.execute("SELECT evidence FROM discovery_recordings_v1 WHERE session=?", (session,)).fetchone()
        if kind.startswith("deep"):
            encoded = b"["*10_000+b"0"+b"]"*10_000
        elif kind=="noncanonical":
            encoded = (old+" ").encode()
        elif kind=="shape":
            body = json.loads(old)
            body["actions"][0]["frames"][0]["role"] = "result"
            from cvplay.storage import canonical
            encoded = canonical(body).encode()
        elif kind=="utf8":
            encoded = b'{"a":"\xff"}'
        else:
            encoded = b" "*(1024*1024+1)
        pin = sha256(encoded).hexdigest()
        db.execute("UPDATE discovery_recordings_v1 SET evidence=CAST(? AS TEXT) WHERE session=?", (encoded,session))
        db.execute("UPDATE discovery_state_session_v1 SET evidence=? WHERE session=?", (pin,session))
    cmd = [sys.executable,"-m","cvplay.discovery_clip","--profile",str(p),"--session",a[0],str(path),
           "--history-reference",session+":"+pin,"--raw-recordings-root",str(p/"sessions")]
    result = subprocess.run(cmd,text=True,capture_output=True,check=False)
    assert result.returncode==2 and not result.stdout and "Traceback" not in result.stderr
    message = "Missing or oversized pinned history evidence" if kind=="oversized" else "Invalid pinned history evidence"
    assert message in result.stderr


def _excursion(profile, colors, action, *, host_timing=False):
    """Own the recorded frames; no game, desktop capture, or dispatch."""
    from cvplay.host_call_timing import CLOCK

    start = fixture._screen(0)
    frames = [start, *(Observation.from_image(Image.new("RGB", fixture._SIZE, c)) for c in colors), start]
    rec = Recording(profile)
    geo = dict(geometry=fixture._GEOMETRY)
    rec.event("session_context", environment=fixture._EVIDENCE_FORMAT_ENV, mode="explore")
    optional = dict(host_call_clock=CLOCK, seconds=2) if host_timing else {}
    rec.event("configuration", mode="hybrid", session_mode="explore",
              action_capabilities=fixture._CAPS.describe(), **optional)
    rec.event("initial_observation", frame=rec.frame(start), **geo)
    rec.event("action_request", step=0, key=action.key, action=action_dict(action),
              before=rec.frame(start), **geo)
    optional = dict(host_call_intervals_us=dict(recapture=[100, 200], dispatch=[300, 400],
                                               post_capture=[500, 600])) if host_timing else {}
    rec.event("action_result", step=0, after=rec.frame(frames[1]), terminal=False, **geo, **optional)
    for remaining in frames[2:]:
        rec.event("temporal_sample", step=0, frame=rec.frame(remaining), **geo)
    optional = dict(host_call_timing_eligible=True, watchdog_stop=False) if host_timing else {}
    rec.event("session_end", steps=1, stop="action budget", terminal=False, **optional)
    assert import_recording(profile, rec.id, fixture._GAME)["status"] == "imported"
    pin = index_session(profile, rec.id)["evidence_sha256"]
    return rec.id, f"{rec.id}:{pin}", tuple(view.png for view in frames)


@pytest.fixture
def excursions(tmp_path):
    if not clip._SECURE_OPEN:
        pytest.skip("Requires descriptor-relative no-follow opens")
    profile = tmp_path / "profile"
    Profile(profile).bind_environment(fixture._EVIDENCE_FORMAT_ENV)
    a = _excursion(profile, ("red",), fixture._TAP, host_timing=True)
    b = _excursion(profile, ("orange",), fixture._IDLE)
    conflict = _excursion(profile, ("red",), fixture._IDLE)
    return profile, a, b, conflict


def _baseline_cli(profile, selector, path, *refs, mode=None, flag=True):
    cmd = [sys.executable, "-m", "cvplay.discovery_clip", "--profile", str(profile), "--session", selector]
    if flag:
        cmd.append("--compare-screenshot-baseline")
    if mode is not None:
        cmd.append(mode)
    if refs:
        cmd.extend(("--raw-recordings-root", str(profile / "sessions")))
    for ref in refs:
        cmd.extend(("--history-reference", ref))
    return subprocess.run([*cmd, str(path)], capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("mode", ["manifest", "numbered", "apng"])
def test_public_baseline_reports_transient_recovery_missed_by_the_endpoint(excursions, tmp_path, mode):
    from cvplay.temporal import analyze_temporal

    if mode == "numbered" and not clip._SECURE_SCAN:
        pytest.skip("Requires descriptor-relative scan")
    p, red, orange, _ = excursions
    db = p / "knowledge.sqlite3"
    before = db.read_bytes()
    path = _input(tmp_path / "ordered", red[2], mode, times=[0, 100, 220] if mode == "manifest" else None)
    arg = {"manifest": None, "numbered": "--numbered-frames", "apng": "--apng"}[mode]
    result = _baseline_cli(p, red[0], path, red[1], orange[1], mode=arg)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    context = report.pop("historical_candidates")
    endpoint = context["screenshot_baseline"]
    assert context["status"] == "unique_in_selected_references"
    assert context["match"] == "contiguous_exact_decoded_rgb"
    assert context["reference_count"] == 2 and context["observation_count"] == 3
    assert endpoint["status"] == "ambiguous_in_selected_references"
    assert endpoint["match"] == "endpoint_exact_decoded_rgb"
    assert len(endpoint["candidates"]) == 3  # original frame, plus both action contexts
    assert context["candidates"][0] in endpoint["candidates"]
    assert context["candidates"][0]["sha256"] == sha256(red[2][0]).hexdigest()
    assert report["samples"][0]["sha256"] == report["samples"][2]["sha256"]
    assert [row["change_from_previous"]["decoded_rgb_changed"] for row in report["samples"][1:]] == [True, True]
    assert not any(context[k] for k in ("globally_exhaustive", "capture_verified", "freshness_verified",
                                        "action_alignment"))
    assert not any(report[k] for k in ("capture_verified", "action_alignment", "dispatch_authority",
                                      "reward_inferred", "causal", "promotion"))
    vanilla = _baseline_cli(p, red[0], path, mode=arg, flag=False)
    assert vanilla.returncode == 0
    assert json.loads(vanilla.stdout) == report
    # Valid host-call metadata is reported only by the separate analyzer.
    temporal = analyze_temporal(p, red[0])
    assert temporal["host_call_timing"]["timed_transitions"] == 1
    assert "host_call_timing" not in report and "host_call_timing" not in context
    assert db.read_bytes() == before


def test_public_baseline_refuses_to_guess_when_order_or_context_is_missing(excursions, tmp_path):
    p, red, orange, conflict = excursions
    start, flash, end = red[2]
    ordered = _input(tmp_path / "ambiguous", (start, flash, end))
    result = _baseline_cli(p, red[0], ordered, red[1], orange[1], conflict[1])
    assert result.returncode == 0, result.stderr
    ambiguous = json.loads(result.stdout)["historical_candidates"]
    assert ambiguous["status"] == "ambiguous_in_selected_references"
    assert len(ambiguous["candidates"]) == 2
    orange_flash = orange[2][1]
    four = _excursion(p, ("red", "orange"), fixture._TAP)
    for name, sequence, refs in (
        ("reordered", (flash, start, end), (red[1], orange[1])),
        ("cross-recording", (flash, end, start, start, orange_flash, end), (red[1], orange[1])),
        ("omitted-intermediate", (start, orange_flash, end), (red[1], four[1])),
    ):
        # The supplied result still ends on the known same RGB screenshot,
        # but these whole ordered windows occur in neither selected recording.
        path = _input(tmp_path / name, sequence)
        result = _baseline_cli(p, red[0], path, *refs)
        assert result.returncode == 0, result.stderr
        row = json.loads(result.stdout)["historical_candidates"]
        assert row["status"] == "no_match_in_selected_references"
        assert not row["candidates"]
        assert row["screenshot_baseline"]["status"] == "ambiguous_in_selected_references"
    path = _input(tmp_path / "unknown", (start, flash, orange_flash))
    result = _baseline_cli(p, red[0], path, red[1])
    assert result.returncode == 0, result.stderr
    row = json.loads(result.stdout)["historical_candidates"]
    assert row["status"] == row["screenshot_baseline"]["status"] == "no_match_in_selected_references"


def test_public_baseline_requires_pinned_inputs_changes_and_frame_budget(excursions, tmp_path, monkeypatch):
    from cvplay import discovery_clip_history

    p, red, orange, _ = excursions
    start, flash, end = red[2]
    for name, frames in (("flat", (start, _reencode(end))), ("many", (start, flash, end) * 3),
                         ("single", (start,)), ("transparent", (start, _reencode(flash, alpha=True), end))):
        path = _input(tmp_path / name, frames)
        result = _baseline_cli(p, red[0], path, red[1], orange[1])
        assert result.returncode == 2 and not result.stdout
    path = _input(tmp_path / "good", red[2])
    for refs in ((), (red[0]+":"+"0"*64, orange[1])):
        result = _baseline_cli(p, red[0], path, *refs)
        assert result.returncode == 2 and not result.stdout
    # No partial report if the screenshot arm alone is over budget.
    monkeypatch.setattr(discovery_clip_history, "MAX_MATCHES", 2)
    selection = ClipHistory(p / "sessions", (red[1], orange[1]), compare_screenshot_baseline=True)
    with pytest.raises(ValueError, match="candidate budget"):
        clip.replay_clip(p, red[0], path, history=selection)
