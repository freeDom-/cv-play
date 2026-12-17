"""Read-only pairing of completed native Explore recordings for the tap-memory retest."""
from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3

from .actions import action_dict
from .core import MAX_FRAME_BYTES, Observation
from .discovery_evidence import _capabilities, _member, _read_recording
from .discovery_retest import ARMS, ID, OUTCOMES, SESSION, SHA, _counts, _match, _object, _read, measure
from .native_backend import NATIVE_ENVIRONMENTS, get_native_backend
from .native_control_memory import MAX_SUMMARY_BYTES, MAX_TAPS, control_scope, hint_score
from .storage import canonical
from .temporal import _events
from .visual_exploration import VisualExplorer

CASE = "roguelike-184"
_CONTEXT_ORDER = ("session_context", "control_observations_loaded", "native_target", "configuration",
                  "initial_observation", "session_end")


def _number(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label}: outside the native Explore bounds")
    return value


def _check_manifest(raw):
    fields = ("schema_version", "source", "id", "case", "build", "backend",
              "goal_id", "operator_restarted", "budget", "trials")
    _object(raw, fields, "evidence manifest")
    if (type(raw["schema_version"]) is not int or raw["schema_version"] != 1
            or raw["source"] != "operator_capture" or raw["case"] != CASE
            or raw["backend"] not in NATIVE_ENVIRONMENTS):
        raise ValueError("This collector requires operator-provided native Explore traces for the Roguelike retest")
    if raw["operator_restarted"] is not True:
        raise ValueError("Declare the operator-performed restart before comparing the resumed arm")
    for key, pattern in (("id", ID), ("build", SHA), ("goal_id", ID)):
        _match(raw[key], pattern, key)
    _counts(raw["budget"], "paired budget")
    _object(raw["trials"], ARMS, "completed trials")
    sessions = set()
    for arm, trial in raw["trials"].items():
        _object(trial, ("session", "outcome"), arm)
        session = _match(trial["session"], SESSION, arm)
        if trial["outcome"] not in OUTCOMES[:-1] or session in sessions:
            raise ValueError("Use three distinct completed recordings with operator-labeled outcomes")
        sessions.add(session)


def _connect(root, backend):
    path = _member(root, "knowledge.sqlite3")
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)
    try:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        if db.execute("SELECT value FROM metadata WHERE key='environment'").fetchone() != (backend,):
            raise ValueError("Recording and profile native backends do not match")
        return db
    except Exception:
        db.close()
        raise


def _summary(raw, keys):
    if type(raw) is not dict or set(raw) - set(keys):
        raise ValueError("Invalid native tap observation summary")
    total = 0
    for counts in raw.values():
        if (type(counts) is not list or len(counts) != 2 or any(type(n) is not int for n in counts)
                or not 1 <= counts[0] <= MAX_TAPS or not 0 <= counts[1] <= counts[0]):
            raise ValueError("Invalid native tap observation counts")
        total += counts[0]
    if total > MAX_TAPS:
        raise ValueError("Native tap summary exceeds its action budget")
    return raw


def _log_metadata(path):
    selected = {}
    order = []
    for row in _events(path):
        kind = row["event"]
        if kind in ("action_request", "action_result", "temporal_sample"):
            if row.get("geometry") != selected.get("initial_observation", {}).get("geometry"):
                raise ValueError("Physical capture rectangle changed during exploration")
        if kind in _CONTEXT_ORDER:
            order.append(kind)
            if len(order) > len(_CONTEXT_ORDER):
                raise ValueError("Invalid native Explore metadata sequence")
            selected[kind] = row
    if tuple(order) != _CONTEXT_ORDER:
        raise ValueError("Missing or repeated native Explore metadata")
    return selected


def _stamp(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _target(backend, context, observed):
    identity = context.get("target_window")
    authority = get_native_backend(backend)
    names = {authority.target_field, *authority.identity_fields}
    if type(identity) is not dict or set(identity) != names or identity != observed.get("target_window"):
        raise ValueError("Authorized and observed native windows differ")
    target = identity[authority.target_field]
    if type(target) is not str or not target.isascii() or not target.isdecimal() or not 1 <= len(target) <= 20:
        raise ValueError("Invalid native window identifier")
    if (backend == "linux-x11" and int(target) > 2**32-1
            or authority.target_metadata(int(target), tuple(identity[key] for key in authority.identity_fields)) != identity):
        raise ValueError("Invalid native window identity")
    return identity


def _scope(recording, context, observed, config, initial, end, build, backend):
    scope = recording["scope"]
    if (recording["mode"] != "explore" or scope["environment"] != backend
            or context.get("build_revision") != build or context.get("workflow") != "dashboard"
            or context.get("network_authorized") is not False or scope["capture_size"] is None):
        raise ValueError("Expected matching, exact-build native dashboard Explore evidence")
    if (config.get("exploration") != "adaptive-native-v3" or config.get("scheduler") != "hybrid"
            or config.get("objective") is not None or config.get("max_requests") != 0
            or type(end.get("http_requests")) is not int or end["http_requests"] != 0):
        raise ValueError("This collector only compares model-free adaptive native Explore")
    report = end.get("exploration")
    if (type(report) is not dict or report.get("policy") != "adaptive-native-v3"
            or report.get("state_representation") != "native-pooled-v1"
            or type(report.get("actions")) is not int or report["actions"] != len(recording["actions"])):
        raise ValueError("Native Explore result does not match the paired observations")
    seconds = _number(config.get("seconds"), 1, 30, "duration")
    limit = _number(config.get("max_actions"), 1, 32, "action budget")
    _number(len(recording["actions"]), 1, limit, "paired actions")
    action_age = _number(config.get("max_age_ms"), 1, 30_000, "capture age")
    settle = _number(config.get("settle_ms", 0), 0, 1000, "settling duration")
    stagnation = _number(report.get("stagnation_limit"), 1, 32, "stagnation limit")
    return dict(scope, target=_target(backend, context, observed), seconds=seconds, max_actions=limit,
                max_age_ms=action_age, settle_ms=settle, stagnation_limit=stagnation,
                initial=recording["initial"]["sha256"], geometry=initial["geometry"])


def _arm(root, trial, build, backend):
    ident = trial["session"]
    directory = _member(_member(root, "sessions", directory=True), ident, directory=True)
    log = _member(directory, "events.jsonl")
    stamp = _stamp(log)
    recording, remember = _read_recording(root, ident, CASE)
    rows = _log_metadata(log)
    if _stamp(log) != stamp:
        raise ValueError("Recording changed during measurement")
    if not remember:
        raise ValueError("Record all three arms with the same explicit saved-control opt-in")
    context, loaded, observed, config, initial, end = (rows[kind] for kind in _CONTEXT_ORDER)
    scope = _scope(recording, context, observed, config, initial, end, build, backend)
    caps = _capabilities(scope["action_capabilities"])
    ledger_scope = control_scope(caps, scope["capture_region"], backend)
    if loaded.get("scope") != json.loads(ledger_scope):
        raise ValueError("Loaded memory scope differs from the native recording")
    summary = _summary(loaded.get("observations"), caps.keys)
    actions = recording["actions"]
    for field in ("matching_sessions", "profile_sessions"):
        _number(loaded.get(field), 0, 1, "loaded control sessions")
    hints = [key for key, counts in sorted(summary.items()) if hint_score(counts)>0]
    if loaded.get("eligible_keys") != hints:
        raise ValueError("Loaded hint keys do not match their recorded support")
    tap_count = sum(action["action"].get("kind") == "tap" and action["action"]["key"] in hints
                    for action in actions)
    reported = _number(end["exploration"].get("prior_supported_taps"), 0, len(actions), "recorded supported taps")
    if reported != tap_count:
        raise ValueError("Reported prior-supported taps do not match the validated actions")
    if actions[0]["frames"][0]["sha256"] != scope["initial"]:
        raise ValueError("First action is not on the matched starting screen")
    tagged = sha256(canonical(dict(initial=recording["initial"], actions=actions)).encode()).hexdigest()
    probes = [(action["frames"][0]["sha256"], canonical(action["action"])) for action in actions]
    elapsed = end.get("elapsed_seconds")
    if type(elapsed) not in (int, float) or not 0 <= elapsed <= 120 or not math.isfinite(elapsed):
        raise ValueError("Invalid recorded exploration duration")
    return dict(scope=scope, caps=caps, ledger_scope=ledger_scope, summary=summary, loaded=loaded,
                first_action=actions[0]["action"], probes=probes, tagged=tagged,
                directory=directory, own=end.get("control_observations"), supported=tap_count,
                trial=dict(trial, cost=dict(actions=len(actions), repeated_probes=len(probes)-len(set(probes)),
                                             model_requests=0, elapsed_ms=math.ceil(1000 * elapsed))))


def _ledger_exists(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_control_observations'").fetchone() is not None


def _ledger_contains(db, session):
    return (_ledger_exists(db) and
            db.execute("SELECT 1 FROM native_control_observations WHERE session=?", (session,)).fetchone() is not None)


def _first_committed(db, first):
    own = first["own"]
    if type(own) is not dict or own.get("commit_eligible") is not True:
        raise ValueError("The first trial did not produce eligible control observations")
    summary = _summary(own.get("session_counts"), first["caps"].keys)
    row = db.execute("""SELECT CASE WHEN length(CAST(summary AS BLOB)) <= ? THEN summary END
                     FROM native_control_observations WHERE session=? AND scope=?""",
                     (MAX_SUMMARY_BYTES, first["trial"]["session"], first["ledger_scope"])).fetchone() if _ledger_exists(db) else None
    if row is None or row[0] != canonical(summary):
        raise ValueError("First trial differs from its stored native control evidence")
    return summary


def _compare_selection(first, resumed, scratch):
    """Check cold choices and the first proposal of the existing warm policy."""
    digest = first["scope"]["initial"]
    image = _member(first["directory"], digest + ".png")
    with image.open("rb") as stream:
        png = stream.read(MAX_FRAME_BYTES+1)
    if not 0 < len(png) <= MAX_FRAME_BYTES or sha256(png).hexdigest() != digest:
        raise ValueError("Starting image changed during measurement")
    observation = Observation(png, 0)
    caps = first["caps"]

    def choose(hints):
        policy = VisualExplorer(caps, adaptive=True, stagnation_limit=first["scope"]["stagnation_limit"])
        policy.set_control_hints(hints)
        policy.start()
        proposed = policy.propose(observation, caps)
        return action_dict(proposed) if proposed is not None else None

    cold, warm = choose({}), choose(resumed["summary"])
    if (cold is None or warm is None or cold != first["first_action"] or cold != scratch["first_action"]
            or warm != resumed["first_action"]):
        raise ValueError("Recorded opening actions disagree with the cold or warm Explore policy")
    return cold != warm


def collect(manifest, warm_profile, scratch_profile):
    """Compare completed recordings only. No capture, dispatch, or profile writes."""
    _check_manifest(manifest)
    warm, cold = (Path(path).resolve() for path in (warm_profile, scratch_profile))
    if warm == cold or _member(warm, "knowledge.sqlite3").samefile(_member(cold, "knowledge.sqlite3")):
        raise ValueError("Scratch must use an independent profile database")
    backend, build = manifest["backend"], manifest["build"]
    arms = {arm: _arm(cold if arm == "scratch" else warm, trial, build, backend)
            for arm, trial in manifest["trials"].items()}
    first, resumed, scratch = (arms[key] for key in ARMS)
    if any(arm["scope"] != first["scope"] for arm in (resumed, scratch)):
        raise ValueError("Pair scope changed: expected the same window, frame, capture, and Explore settings")
    if len({arm["tagged"] for arm in arms.values()}) != len(ARMS):
        raise ValueError("A recording was copied across paired trials")
    for arm in (first, scratch):
        if (arm["loaded"]["profile_sessions"] or arm["loaded"]["matching_sessions"] or arm["summary"]
                or arm["supported"]):
            raise ValueError("The first and scratch arms must start with clean native memory")
    with closing(_connect(warm, backend)) as warm_db, closing(_connect(cold, backend)) as cold_db:
        prior = _first_committed(warm_db, first)
        if (_ledger_contains(warm_db, scratch["trial"]["session"])
                or any(_ledger_contains(cold_db, arm["trial"]["session"]) for arm in (first, resumed))):
            raise ValueError("Scratch and warm profiles contain each other's trial evidence")
        if (resumed["loaded"]["profile_sessions"] != 1 or resumed["loaded"]["matching_sessions"] != 1
                or resumed["summary"] != prior or resumed["supported"] < 1):
            raise ValueError("Resumed trial must load and use the exact first trial's control observations")
    choice_changed = _compare_selection(first, resumed, scratch)
    report = dict(schema_version=1, source="operator_capture", build=build, backend=backend,
                  pairs=[dict(id=manifest["id"], case=CASE, budget=manifest["budget"],
                              trials={arm: evidence["trial"] for arm, evidence in arms.items()})])
    # The first trace supplies a frozen reference for both re-runs. Keep
    # these cross-run probes separate from #223's per-trial repeat counts.
    reference = set(first["probes"])
    reused = {arm: sum(probe in reference for probe in arms[arm]["probes"])
              for arm in ("resumed", "scratch")}
    return dict(report=report, comparison=measure(report), goal_id=manifest["goal_id"],
                reference_probe_repeats=reused,
                resumed_minus_scratch_reference_probes=reused["resumed"]-reused["scratch"],
                prior_supported_taps=resumed["supported"], opening_choice_changed_with_prior=choice_changed,
                operator_restart_declared=True, restart_verified=False, physical_delivery_verified=False,
                native_qualified=False)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--warm-profile", type=Path, required=True)
    parser.add_argument("--scratch-profile", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = collect(_read(args.manifest), args.warm_profile, args.scratch_profile)
    except (OSError, ValueError, sqlite3.Error, RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
