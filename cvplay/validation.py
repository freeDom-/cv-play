"""Operator-run integration validation. Native frames never leave this process."""
from contextlib import closing
from io import BytesIO
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import math
import json
import sqlite3
import platform
import statistics
import sys
import time

from PIL import Image, __version__ as pillow_version

from .actions import capabilities_for
from .algorithms import create_algorithm
from .core import Action
from .demo import DemoGame
from .integration import stop_requested
from .models import ModelRequestError

SCHEMA_VERSION = 1
MAX_SAMPLES = 10


def _samples(count):
    if type(count) is not int or not 1 <= count <= MAX_SAMPLES:
        raise ValueError("Integration samples must be 1–10")


def _timed(function, times):
    started = time.perf_counter_ns()
    try:
        return function()
    finally:
        times.append((time.perf_counter_ns()-started)/1e6)


def latency(values):
    if not values:
        return None
    values = sorted(values)
    return dict(count=len(values),min_ms=round(values[0],3),
                median_ms=round(statistics.median(values),3),
                p95_ms=round(values[math.ceil(.95*len(values))-1],3),
                max_ms=round(values[-1],3))


def local_validation(samples=3):
    """Measure a synthetic local environment, not desktop or model performance."""
    _samples(samples)
    times = {key:[] for key in ("capture","decision","dispatch","post_capture")}
    env = DemoGame()
    try:
        policy = create_algorithm("key-v1")
        caps = capabilities_for(env)
        for seed in range(samples):
            env.reset(seed)
            obs = _timed(env.observe,times["capture"])
            decision = _timed(lambda:policy.decide(obs,caps.keys,[],"Explore"),times["decision"])
            caps.authorize(decision.action)
            outcome = _timed(lambda:env.act(decision.action),times["dispatch"])
            _timed(env.observe,times["post_capture"])
            policy.observe_outcome(obs,decision.action,outcome,"native")
        return dict(status="passed",requested=True,scope="synthetic-local",
                    latency={key:latency(v) for key,v in times.items()})
    finally:
        env.close()


def _native_supported():
    return sys.platform == "win32"


def _native_args(hwnd,key,samples,authorize,stop_file):
    _samples(samples)
    if authorize is not True:
        raise ValueError("Explicit native window authorization required")
    if type(hwnd) is not int or hwnd <= 0:
        raise ValueError("Positive window handle required")
    action = Action(key) if key is not None else None
    if key == "f12":
        raise ValueError("F12 is reserved for emergency stop")
    if stop_file is not None:
        stop_file = Path(stop_file)
        if not stop_file.is_absolute() or stop_requested(stop_file):
            raise ValueError("Stop sentinel must be an absent absolute path in an existing private directory")
    return action,stop_file


def native_validation(hwnd, *, key=None, samples=3, authorize=False, stop_file=None):
    """Capture a foreground window and optionally dispatch one human-selected tap.

    Never sends an image to a model; the adapter owns foreground, identity,
    input lease, F12 and stop checks. Successful dispatch is not verified delivery.
    """
    action,stop_file = _native_args(hwnd,key,samples,authorize,stop_file)
    result = dict(status="unsupported",requested=True,scope="native-windows",
                  tap_requested=action is not None,tap_attempted=False,tap_dispatched=False,
                  delivery_verified=False,immediate_frame_changed=None,dimensions=None)
    if not _native_supported():
        return dict(result,reason="native_windows_python_required")
    times = {key:[] for key in ("capture","dispatch","post_capture")}
    env = None
    try:
        from .windows import WindowsGame
        env = WindowsGame(hwnd,(key,) if action else ("a",),stop_file=stop_file,capture_only=action is None)
        before = None
        for _ in range(samples):
            before = _timed(env.observe,times["capture"])
            with Image.open(BytesIO(before.png)) as frame:
                result["dimensions"] = list(frame.size)
        if action is not None:
            if time.monotonic()-before.captured_at > 5:
                raise RuntimeError("Stale diagnostic capture")
            result["tap_attempted"] = True
            _timed(lambda:env.act(action),times["dispatch"])
            result["tap_dispatched"] = True
            after = _timed(env.observe,times["post_capture"])
            result["immediate_frame_changed"] = after.digest != before.digest
        capture=getattr(env,"capture_diagnostics",lambda:None)()
        if capture is not None:
            result["capture"]=capture
        result["status"] = "failed" if capture and capture["quality"]["suspect"] else "passed"
    except Exception as exc:
        # Never include arbitrary exception text, window names or screenshot data.
        result.update(status="failed",error_type=type(exc).__name__)
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as exc:
                result.update(status="failed",cleanup_error_type=type(exc).__name__)
    result["latency"] = {key:latency(v) for key,v in times.items()}
    return result


def model_validation(factory, *, authorize=False):
    """Run only synthetic visual probes, with explicit network authorization."""
    if authorize is not True or not callable(factory):
        raise ValueError("Explicit model authorization and configured factory required")
    started = time.perf_counter_ns()
    model = None
    try:
        model = factory()
        report = model.check(include_timings=True, include_action_probe=True)
        passed = report["vision_probe_passed"] is True and report["action_probe_passed"] is True
        return dict(status="passed" if passed else "failed",requested=True,
                    scope="synthetic-vision-endpoint",listed=report["listed"],
                    vision_probes=report["vision_probes"],action_probes=report["action_probes"],requests=report["requests"],
                    latency=report["latency"],structured_json_requested=report["structured_json_requested"],
                    **{key:report[key] for key in ("structured_json_mode","structured_json_effective",
                        "reasoning_effort","reasoning_backend","completion") if key in report},
                    elapsed_ms=round((time.perf_counter_ns()-started)/1e6,3))
    except Exception as exc:
        return dict(status="failed",requested=True,scope="synthetic-vision-endpoint",
                    error_type=type(exc).__name__,
                    http_status=exc.status if isinstance(exc,ModelRequestError) else None,
                    requests=getattr(model,"calls",0) if type(getattr(model,"calls",0)) is int else 0,
                    elapsed_ms=round((time.perf_counter_ns()-started)/1e6,3))


def validate_integrations(*, samples=3, model_factory=None, authorize_model=False,
                          hwnd=None, key=None, authorize_window=False, stop_file=None,
                          before_native=None):
    _samples(samples)
    if type(authorize_model) is not bool or authorize_model != (model_factory is not None):
        raise ValueError("Model probe and explicit authorization must be paired")
    if type(authorize_window) is not bool or authorize_window != (hwnd is not None):
        raise ValueError("Native window and explicit authorization must be paired")
    if hwnd is None and (key is not None or stop_file is not None):
        raise ValueError("Test key and stop sentinel require a native window")
    if model_factory is not None and not callable(model_factory):
        raise ValueError("Invalid model factory")
    if hwnd is not None:
        _native_args(hwnd,key,samples,authorize_window,stop_file)
    try:
        local = local_validation(samples)
    except Exception as exc:
        local = dict(status="failed",requested=True,scope="synthetic-local",error_type=type(exc).__name__)
    native = dict(status="not_requested",requested=False)
    if hwnd is not None:
        try:
            if _native_supported() and before_native is not None:
                before_native()
            native = native_validation(hwnd,key=key,samples=samples,authorize=authorize_window,stop_file=stop_file)
        except Exception as exc:
            native = dict(status="failed",requested=True,scope="native-windows",
                          tap_requested=key is not None,tap_attempted=False,tap_dispatched=False,
                          delivery_verified=False,error_type=type(exc).__name__)
    remote = (model_validation(model_factory,authorize=authorize_model) if model_factory is not None
              else dict(status="not_requested",requested=False))
    checks = dict(local=local,native=native,model=remote)
    try:
        release = version("cv-play")
    except PackageNotFoundError:
        release = None
    return dict(schema_version=SCHEMA_VERSION,cv_play_version=release,python=platform.python_version(),platform=sys.platform,
                pillow=pillow_version,checks=checks,
                passed=all(check["status"]=="passed" for check in checks.values() if check["requested"]),
                native_delivery_verified=False,game_learning_verified=False,
                timings_include_failed_attempts=True)


class ReadOnlyModelProfile:
    """Minimal stored configuration reader; never initializes or migrates a profile."""
    def __init__(self, root):
        self.path = Path(root)/"knowledge.sqlite3"

    def setting(self, key):
        if key != "model_config" or not self.path.is_file():
            raise ValueError("Register a model or supply --endpoint and --model")
        with closing(sqlite3.connect(self.path.resolve().as_uri()+"?mode=ro",uri=True,timeout=10)) as db:
            db.execute("PRAGMA query_only=ON")
            row = db.execute("SELECT value FROM metadata WHERE key='model_config' AND length(value)<=16384").fetchone()
        return json.loads(row[0]) if row else None
