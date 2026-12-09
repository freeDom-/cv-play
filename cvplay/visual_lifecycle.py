"""Abstaining visual phase recognition and candidate-only lifecycle actions.

Human phase annotations are not game truth. No action is dispatched and a
screen label cannot authorize a restart, stop native input or supply reward.
"""
from collections import Counter
import json
from pathlib import Path

from PIL import __version__ as pillow_version

from .recorded_objectives import (
    _dataset, _disjoint, _separate, _ids, _unique, _digest,
    MAX_MANIFEST, MAX_STEPS, SCOPE,
)
from .replay import _read, DIGEST
from .reasoning_artifacts import ReasoningArtifacts
from .objective_discovery import score_counts, qualifies
from .storage import canonical

KIND = "visual-lifecycle-v1"
PHASES = ("menu", "playing", "paused", "ended")
START_PHASES = ("menu", "paused", "ended")
MAX_PROTOTYPES = 32
MAX_ACTIONS = 32
MIN_SIMILARITY = .8
MIN_MARGIN = .15
MIN_ACTION_SUPPORT = 2


def parse_manifest(raw):
    if (type(raw) is not dict or set(raw) != {"schema_version", "game", "sessions"}
            or type(raw["schema_version"]) is not int or raw["schema_version"] != 1
            or type(raw["game"]) is not str or not SCOPE.fullmatch(raw["game"])
            or type(raw["sessions"]) is not list):
        raise ValueError("Invalid lifecycle annotation manifest")
    sessions = raw["sessions"]
    if any(type(s) is not dict or set(s) != {"id", "log_sha256", "labels"}
           or type(s["log_sha256"]) is not str or not DIGEST.fullmatch(s["log_sha256"])
           for s in sessions):
        raise ValueError("Invalid lifecycle annotation session")
    _ids([s["id"] for s in sessions])
    total = 0
    for session in sessions:
        if type(session["labels"]) is not list or len(session["labels"]) > MAX_STEPS:
            raise ValueError("Invalid lifecycle labels")
        seen = set()
        for row in session["labels"]:
            if (type(row) is not dict or set(row) != {"step", "before", "after"}
                    or type(row["step"]) is not int or not 0 <= row["step"] < MAX_STEPS
                    or row["step"] in seen or all(row[k] is None for k in ("before", "after"))
                    or any(row[k] is not None and (type(row[k]) is not str or row[k] not in PHASES)
                           for k in ("before", "after"))):
                raise ValueError("Invalid lifecycle annotation")
            seen.add(row["step"])
            total += 1
            if total > MAX_STEPS:
                raise ValueError("Lifecycle annotation budget exceeded")
    if len(canonical(raw).encode()) > MAX_MANIFEST:
        raise ValueError("Lifecycle manifest exceeds budget")
    return raw


def load_manifest(path):
    return parse_manifest(json.loads(_read(Path(path), MAX_MANIFEST), object_pairs_hook=_unique))


def _collect(root, manifest):
    manifest = parse_manifest(manifest)
    sessions = [dict(id=s["id"], log_sha256=s["log_sha256"], labels=[])
                for s in manifest["sessions"]]
    rows, meta = _dataset(root, sessions)
    labels = {(s["id"], row["step"]): (row["before"], row["after"])
              for s in manifest["sessions"] for row in s["labels"]}
    if not labels.keys() <= {(s.session, s.step) for s in rows}:
        raise ValueError("Lifecycle labels reference missing steps")
    frames, transitions = {}, []
    for row in rows:
        a, b = labels.get((row.session, row.step), (None, None))
        for digest, feature, phase in zip(row.pair, (row.before, row.after), (a, b)):
            if phase is None:
                continue
            if digest in frames and frames[digest] != (feature, phase):
                raise ValueError("Identical decoded frames have contradictory phase labels")
            frames[digest] = (feature, phase)
        if a is not None:
            transitions.append((row, a, b))
    return frames, transitions, dict(meta, labeled_frames=len(frames),
                                    labeled_transitions=sum(b is not None for _, _, b in transitions),
                                    unknown_transition_outcomes=sum(b is None for _, _, b in transitions),
                                    annotation_sha256=_digest(manifest))


def _encode(features):
    return [[name, list(color) if color is not None else None, n] for name, color, n in features]


def _signature(features):
    return {(name, tuple(color) if color is not None else None): n for name, color, n in features}


def _similarity(left, right):
    a, b = _signature(left), _signature(right)
    keys = a.keys() | b.keys()
    total = sum(max(a.get(k, 0), b.get(k, 0)) for k in keys)
    return sum(min(a.get(k, 0), b.get(k, 0)) for k in keys) / total if total else 0.


def _fit_prototypes(frames):
    votes = {phase: Counter() for phase in PHASES}
    for feature, phase in frames.values():
        if feature:
            votes[phase][canonical(_encode(feature))] += 1
    return {phase: [json.loads(raw) for raw, _ in sorted(votes[phase].items(),
                        key=lambda item: (-item[1], item[0]))[:MAX_PROTOTYPES]]
            for phase in PHASES}


def predict(features, prototypes):
    """Match region inventories, not semantic state or calibrated confidence."""
    scores = {phase: max((_similarity(features, p) for p in prototypes[phase]), default=0.)
              for phase in PHASES}
    ranked = sorted(PHASES, key=lambda p: -scores[p])
    first, second = ranked[:2]
    confident = scores[first] >= MIN_SIMILARITY and scores[first] - scores[second] >= MIN_MARGIN
    return dict(phase=first if confident else None, similarities=scores,
                margin=scores[first]-scores[second], confidence_kind="heuristic_similarity")


def _metrics(frames, prototypes):
    rows = [(phase, predict(feature, prototypes)["phase"]) for feature, phase in frames.values()]
    metrics = {}
    for phase in PHASES:
        tp = sum(actual == phase and prediction == phase for actual, prediction in rows)
        fp = sum(actual != phase and prediction == phase for actual, prediction in rows)
        fn = sum(actual == phase and prediction != phase for actual, prediction in rows)
        tn = len(rows)-tp-fp-fn
        metrics[phase] = score_counts(tp, fp, tn, fn)
    return dict(phases=metrics, labeled=len(rows),
                abstained=sum(prediction is None for _, prediction in rows),
                correct=sum(actual == prediction for actual, prediction in rows))


def _action_stats(transitions, phase, key, prototypes):
    # Scope is exact recorded action identity, not a synthesized key or location.
    rows = {}
    for row, before, after in transitions:
        if before == phase and row.action == key:
            success = None if after is None else (
                after == "playing" and predict(row.before, prototypes)["phase"] == phase
                and predict(row.after, prototypes)["phase"] == "playing")
            # A duplicate pair cannot inflate support, including across sessions.
            # Unknown labels remain unknown; any observed failure is retained.
            old = rows.get(row.pair)
            if old is None or old[0] is True and success is not True or old[0] is None and success is False:
                rows[row.pair] = (success, row.session)
    return dict(attempts=len(rows), successes=sum(v is True for v, _ in rows.values()),
                failures=sum(v is False for v, _ in rows.values()),
                unknown=sum(v is None for v, _ in rows.values()),
                successful_sessions=len({s for v,s in rows.values() if v is True}))


def _action_pass(stats):
    return (stats["successes"] >= MIN_ACTION_SUPPORT and stats["successful_sessions"] >= 2
            and stats["failures"] == 0 and stats["unknown"] == 0)


def _candidate_actions(train, dev, prototypes, gates):
    # Candidate enumeration and order use training only.
    counts = Counter((before, row.action) for row, before, after in train
                     if before in START_PHASES and after == "playing")
    choices = sorted(counts, key=lambda k: (-counts[k], k))[:MAX_ACTIONS]
    result = []
    for phase, key in choices:
        a, b = (_action_stats(rows, phase, key, prototypes) for rows in (train, dev))
        result.append(dict(from_phase=phase, to_phase="playing", action=key,
                           training=a, development=b,
                           accepted=gates[phase] and gates["playing"] and
                                    _action_pass(a) and _action_pass(b)))
    return result


def _build(source, train, development):
    train, development = parse_manifest(train), parse_manifest(development)
    if train["game"] != development["game"]:
        raise ValueError("Lifecycle game scope differs")
    if {s["id"] for s in train["sessions"]} & {s["id"] for s in development["sessions"]}:
        raise ValueError("Lifecycle session split overlap")
    a, at, am = _collect(source, train)
    b, bt, bm = _collect(source, development)
    _disjoint(am, bm)
    prototypes = _fit_prototypes(a)
    training, dev = _metrics(a, prototypes), _metrics(b, prototypes)
    gates = {phase: qualifies(training["phases"][phase]) and qualifies(dev["phases"][phase])
             for phase in PHASES}
    return dict(schema_version=1, renderer=pillow_version, game=train["game"],
                train_manifest=train, development_manifest=development, training=am, development=bm,
                prototypes=prototypes, training_metrics=training, development_metrics=dev,
                development_gates=gates, actions=_candidate_actions(at, bt, prototypes, gates),
                label_source="operator_annotation", native_authority=False,
                action_authority=False, promotion=False, holdout_evaluated=False)


def fit(source, root, train, development):
    _separate(source, root)
    payload = _build(source, train, development)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    ident = ReasoningArtifacts(root).save(KIND, payload)
    return dict(artifact=ident, **payload)


def validate(source, root, ident, holdout):
    _separate(source, root)
    stored = ReasoningArtifacts(root).load(KIND, ident)
    if (stored.get("schema_version") != 1 or "train_manifest" not in stored
            or "development_manifest" not in stored):
        raise ValueError("Invalid frozen lifecycle artifact")
    rebuilt = _build(source, stored["train_manifest"], stored["development_manifest"])
    if canonical(rebuilt) != canonical(stored):
        raise ValueError("Frozen lifecycle evidence differs")
    holdout = load_manifest(holdout) if isinstance(holdout, Path) else parse_manifest(holdout)
    if holdout["game"] != rebuilt["game"]:
        raise ValueError("Lifecycle game scope differs")
    prior = {r["session"] for key in ("training", "development") for r in rebuilt[key]["recordings"]}
    if prior & {s["id"] for s in holdout["sessions"]}:
        raise ValueError("Lifecycle session split overlap")
    frames, transitions, meta = _collect(source, holdout)
    _disjoint(rebuilt["training"], meta)
    _disjoint(rebuilt["development"], meta)
    prototypes = rebuilt["prototypes"]
    metrics = _metrics(frames, prototypes)
    gates = {phase: rebuilt["development_gates"][phase] and qualifies(metrics["phases"][phase])
             for phase in PHASES}
    actions = []
    for candidate in rebuilt["actions"]:
        phase, key = candidate["from_phase"], candidate["action"]
        stats = _action_stats(transitions, phase, key, prototypes)
        actions.append(dict(from_phase=phase, to_phase="playing", action=key,
                            holdout=stats, validated=candidate["accepted"] and gates[phase]
                            and gates["playing"] and _action_pass(stats)))
    return dict(artifact=ident, game=rebuilt["game"], holdout=meta, metrics=metrics,
                validated_phases=gates, actions=actions, label_source="operator_annotation",
                native_authority=False, action_authority=False, promotion=False, holdout_evaluated=True)
