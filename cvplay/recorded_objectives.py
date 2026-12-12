"""Visual cue discovery on completed, explicitly scoped local recordings.

Unlabeled changes are hypotheses, never rewards. Optional human annotations
are independent of engine reward fields and never become native evidence.
All fitting and validation is offline, with no action dispatch.
"""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

from PIL import Image, __version__ as pillow_version

from .objective_discovery import score_counts, qualifies, predicts
from .reasoning_data import features
from .reasoning_artifacts import ReasoningArtifacts
from .replay import _read, _frame, _caps, _action, SESSION, DIGEST
from .storage import canonical
from .temporal import _time

KIND = "recorded-objectives-v1"
TARGETS = ("progress", "failure", "terminal")
MAX_SESSIONS = 16
MAX_STEPS = 256
MAX_CUES = 256
MAX_BYTES = 64 * 1024 * 1024
MAX_MANIFEST = 256 * 1024
MAX_LOG = 4 * 1024 * 1024
SCOPE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9 _.-]{0,79}")


def _digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate manifest or event field")
        result[key] = value
    return result


def _ids(ids):
    if (type(ids) not in (list, tuple) or not 1 <= len(ids) <= MAX_SESSIONS
            or any(type(s) is not str or not SESSION.fullmatch(s) for s in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Expected distinct recording session identities")
    return list(ids)


def parse_manifest(raw):
    if (type(raw) is not dict or set(raw) != {"schema_version", "game", "sessions"}
            or type(raw["schema_version"]) is not int or raw["schema_version"] != 1
            or type(raw["game"]) is not str or not SCOPE.fullmatch(raw["game"])
            or type(raw["sessions"]) is not list):
        raise ValueError("Invalid visual objective annotation manifest")
    sessions = raw["sessions"]
    if any(type(s) is not dict or set(s) != {"id", "log_sha256", "labels"}
           or type(s["log_sha256"]) is not str or not DIGEST.fullmatch(s["log_sha256"])
           for s in sessions):
        raise ValueError("Invalid annotation session")
    _ids([s["id"] for s in sessions])
    total = 0
    for session in sessions:
        rows = session["labels"]
        if type(rows) is not list or len(rows) > MAX_STEPS:
            raise ValueError("Invalid annotation rows")
        seen = set()
        for row in rows:
            if (type(row) is not dict or set(row) != {"step", *TARGETS}
                    or type(row["step"]) is not int or not 0 <= row["step"] < MAX_STEPS
                    or row["step"] in seen or any(row[t] is not None and type(row[t]) is not bool for t in TARGETS)
                    or all(row[t] is None for t in TARGETS)
                    or (row["progress"] is True and row["failure"] is True)):
                raise ValueError("Invalid or contradictory operator annotation")
            seen.add(row["step"])
            total += 1
            if total > MAX_STEPS:
                raise ValueError("Annotation budget exceeded")
    if len(canonical(raw).encode()) > MAX_MANIFEST:
        raise ValueError("Annotation manifest exceeds budget")
    return raw


def load_manifest(path):
    return parse_manifest(json.loads(_read(Path(path), MAX_MANIFEST), object_pairs_hook=_unique))


@dataclass(frozen=True)
class Sample:
    session: str
    step: int
    before: tuple
    after: tuple
    pair: tuple
    labels: tuple
    action: str = ""

    def describe(self):
        def encode(values):
            return [[name, list(color) if color is not None else None, count]
                    for name, color, count in values]
        return dict(session=self.session, step=self.step, pair=list(self.pair),
                    before=encode(self.before), after=encode(self.after),
                    labels=dict(zip(TARGETS, self.labels)))


def decoded_digest(data):
    with Image.open(BytesIO(data)) as image:
        if image.format != "PNG" or image.mode != "RGB" or not 1<=image.width<=1280 or not 1<=image.height<=960:
            raise ValueError("Invalid recorded RGB frame")
        return sha256(f"{image.width}x{image.height}:".encode()+image.tobytes()).hexdigest()


def _dataset(root, sessions, *, operator_contexts=None):
    root = Path(root)
    if root.is_symlink() or not root.is_dir() or (root / "sessions").is_symlink():
        raise ValueError("Expected local recording directory")
    _ids([s["id"] for s in sessions])
    samples, identities, decoded, cache = [], [], set(), {}
    budget = MAX_BYTES
    capabilities = None

    for session in sessions:
        ident = session["id"]
        path = root / "sessions" / ident
        if not path.is_dir() or path.is_symlink():
            raise ValueError("Invalid recording directory")
        log = _read(path / "events.jsonl", min(MAX_LOG, budget))
        budget -= len(log)
        log_hash = sha256(log).hexdigest()
        if session.get("log_sha256", log_hash) != log_hash:
            raise ValueError("Annotation recording checksum differs")
        if log.count(b"\n") > 4096:
            raise ValueError("Recording event budget exceeded")
        lines = log.splitlines()
        if len(lines) > 4096 or any(len(line) > 256 * 1024 for line in lines):
            raise ValueError("Recording event budget exceeded")
        events = [json.loads(line, object_pairs_hook=_unique) for line in lines]
        if (len(events) < 3 or
                any(type(e) is not dict or type(e.get("event")) is not str for e in events)
                or events[0]["event"] != "session_start"
                or sum(e["event"] == "session_start" for e in events) != 1
                or sum(e["event"] == "configuration" for e in events) != 1
                or events[-1]["event"] != "session_end"
                or sum(e["event"] == "session_end" for e in events) != 1
                or any(e["event"] in ("session_error","action_skipped") for e in events)):
            raise ValueError("Expected complete engine recording")
        config_index=1
        if events[1]["event"]=="session_context":
            context=events[1]
            if type(context.get("schema_version")) is not int or context["schema_version"]!=2:
                raise ValueError("Unsupported recording context")
            config_index+=1
            if events[config_index]["event"]=="native_target":
                target=events[config_index].get("target_window")
                expected=context.get("target_window")
                if (context.get("environment")!="windows" or type(target) is not dict or type(expected) is not dict
                        or target.get("hwnd")!=expected.get("hwnd")
                        or any(expected.get(k) is not None and expected[k]!=target.get(k) for k in ("tid","pid"))):
                    raise ValueError("Invalid native target recording context")
                config_index+=1
        if (config_index>=len(events)-1 or events[config_index]["event"]!="configuration"
                or sum(e["event"]=="session_context" for e in events)!=(1 if config_index>1 else 0)
                or sum(e["event"]=="native_target" for e in events)!=(1 if config_index==3 else 0)):
            raise ValueError("Expected complete engine recording")
        config=events[config_index]
        times = [_time(event.get("elapsed")) for event in events]
        if any(a > b for a, b in zip(times, times[1:])):
            raise ValueError("Recording timestamps out of order")
        if operator_contexts is not None and (config.get("mode") != "operator-visual-demo"
                or config.get("operator_demonstration") != operator_contexts.get(ident)
                or config.get("learn") is not False or config.get("objective") is not None
                or config.get("tool") is not None or config.get("skills") != []
                or config.get("temporal_samples") != 0 or config.get("plan") is not None):
            raise ValueError("Recording is not an explicit operator demonstration")
        caps = _caps(config.get("action_capabilities"))
        if capabilities is None:
            capabilities = caps.describe()
        if caps.describe() != capabilities:
            raise ValueError("Recording capability scope differs")
        identities.append(dict(session=ident, log_sha256=log_hash))

        def frame(name):
            nonlocal budget
            if type(name) is not str or not name.endswith(".png") or not DIGEST.fullmatch(name[:-4]):
                raise ValueError("Invalid visual frame name")
            key = (ident, name)
            if key not in cache:
                # Reject oversized input before the shared frame decoder reads it.
                file = path / name
                if file.is_symlink() or not file.is_file() or file.stat().st_size > budget:
                    raise ValueError("Recording frame byte budget exceeded")
                data = _frame(path, name, name[:-4])
                budget -= len(data)
                if budget < 0:
                    raise ValueError("Recording frame byte budget exceeded")
                pixel_hash = decoded_digest(data)
                cache[key] = (pixel_hash, features(data))
                decoded.add(pixel_hash)
            return cache[key]

        labels = {row["step"]: tuple(row[t] for t in TARGETS) for row in session["labels"]}
        initial, pending, last_terminal, step = False, None, False, 0
        passive = 0
        key = None
        for event in events[config_index+1:-1]:
            kind = event["event"]
            if kind == "initial_observation":
                if initial or pending is not None or step or type(event.get("terminal")) is not bool:
                    raise ValueError("Invalid initial observation")
                frame(event.get("frame"))
                initial, last_terminal = True, event["terminal"]
            elif kind == "action_request":
                if (not initial or last_terminal or pending is not None
                        or type(event.get("step")) is not int or event["step"] != step
                        or len(samples) >= MAX_STEPS):
                    raise ValueError("Invalid action request sequence")
                if operator_contexts is not None and event.get("source") != "operator":
                    raise ValueError("Demonstration action is not operator-selected")
                key = _action(event.get("key"), caps).key
                pending = frame(event.get("before"))
                passive = 0
            elif kind == "action_result":
                if (pending is None or type(event.get("step")) is not int
                        or event["step"] != step or type(event.get("terminal")) is not bool):
                    raise ValueError("Invalid action result sequence")
                after = frame(event.get("after"))
                samples.append(Sample(ident, step, pending[1], after[1],
                                      (pending[0], after[0]), labels.get(step, (None,) * len(TARGETS)), key))
                pending, last_terminal, step = None, event["terminal"], step + 1
            elif kind == "temporal_sample":
                if (pending is not None or last_terminal or not step or passive >= 4
                        or type(event.get("step")) is not int or event["step"] != step - 1):
                    raise ValueError("Invalid passive sample sequence")
                frame(event.get("frame"))
                passive += 1
        end = events[-1]
        if (not initial or pending is not None or not step
                or type(end.get("steps")) is not int or end["steps"] != step
                or end.get("terminal") is not last_terminal or any(i >= step for i in labels)):
            raise ValueError("Recording or annotation totals differ")
    return samples, dict(capabilities=capabilities, recordings=identities,
                         frames=sorted(decoded), samples=len(samples),
                         dataset_sha256=_digest([s.describe() for s in samples]),
                         bytes=MAX_BYTES-budget)


def _pool(samples):
    """Enumerate observed count transitions; cap by deterministic support."""
    votes = Counter()
    for sample in samples:
        old = {(name, color): count for name, color, count in sample.before}
        new = {(name, color): count for name, color, count in sample.after}
        for name, color in old.keys() | new.keys():
            a, b = old.get((name, color), 0), new.get((name, color), 0)
            for count in range(1, max(a, b) + 1):
                if b >= count:
                    votes[name, color, "present", count] += 1
                if a < count <= b:
                    votes[name, color, "appears", count] += 1
                if b < count <= a:
                    votes[name, color, "disappears", count] += 1
    ranked = sorted(votes.items(), key=lambda item: (-item[1], item[0][2] == "present",
                    item[0][0], item[0][1] or (), item[0][2], item[0][3]))
    return [(dict(label=name, color=list(color) if color is not None else None,
                  mode=mode, count=count), support)
            for (name, color, mode, count), support in ranked[:MAX_CUES]]


def _labeled(samples, index):
    unique = {}
    for sample in samples:
        label = sample.labels[index]
        if label is None:
            continue
        if sample.pair in unique and unique[sample.pair].labels[index] != label:
            raise ValueError("Identical decoded visual transitions have contradictory annotations")
        unique.setdefault(sample.pair, sample)
    return list(unique.values())


def _metrics(cue, samples, index):
    tp = fp = tn = fn = 0
    for row in samples:
        positive = row.labels[index]
        predicted = cue is not None and predicts(cue, row)
        if positive and predicted:
            tp += 1
        elif predicted:
            fp += 1
        elif positive:
            fn += 1
        else:
            tn += 1
    return score_counts(tp, fp, tn, fn)


def _fit(train, development, pool):
    results = []
    for index, target in enumerate(TARGETS):
        a, b = _labeled(train, index), _labeled(development, index)
        scores = [(cue, _metrics(cue, a, index)) for cue, _ in pool]
        eligible = [(cue, score) for cue, score in scores if qualifies(score)]
        cue = max(eligible, key=lambda pair: pair[1]["balanced_accuracy"])[0] if eligible else None
        training, dev = _metrics(cue, a, index), _metrics(cue, b, index)
        results.append(dict(target=target, cue=cue, training=training, development=dev,
                            training_labels=len(a), development_labels=len(b),
                            accepted=cue is not None and qualifies(training) and qualifies(dev)))
    return results


def _disjoint(a, b):
    if ({r["session"] for r in a["recordings"]} & {r["session"] for r in b["recordings"]}
            or set(a["frames"]) & set(b["frames"])):
        raise ValueError("Visual objective split overlap")
    if a["capabilities"] != b["capabilities"]:
        raise ValueError("Visual objective capability scope differs")


def _separate(source, destination):
    a, b = Path(source).resolve(), Path(destination).resolve()
    if a == b or a in b.parents or b in a.parents:
        raise ValueError("Objective artifacts must be separate from recordings")


def scan(root, sessions):
    samples, metadata = _dataset(root, [dict(id=s, labels=[]) for s in _ids(sessions)])
    return dict(schema_version=1, dataset=metadata,
                hypotheses=[dict(cue=cue, observed_support=n) for cue, n in _pool(samples)],
                annotation_steps=[dict(session=s.session, step=s.step) for s in samples],
                direction_known=False, native_authority=False, promotion=False)


def _build(source, train, development):
    train, development = parse_manifest(train), parse_manifest(development)
    if train["game"] != development["game"]:
        raise ValueError("Visual objective game scope differs")
    if {s["id"] for s in train["sessions"]} & {s["id"] for s in development["sessions"]}:
        raise ValueError("Visual objective session split overlap")
    a, am = _dataset(source, train["sessions"])
    b, bm = _dataset(source, development["sessions"])
    _disjoint(am, bm)
    pool = _pool(a)
    return dict(schema_version=1, renderer=pillow_version, game=train["game"],
                train_manifest=train, development_manifest=development, training=am, development=bm,
                candidates=len(pool), objectives=_fit(a, b, pool),
                label_source="operator_annotation", native_authority=False, causal=False,
                promotion=False, holdout_evaluated=False)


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
    # Reconstruct the frozen candidate and original split evidence BEFORE
    # reading any holdout recording. No holdout-based refitting.
    if (stored.get("schema_version") != 1 or "train_manifest" not in stored
            or "development_manifest" not in stored):
        raise ValueError("Invalid frozen visual objective artifact")
    rebuilt = _build(source, stored["train_manifest"], stored["development_manifest"])
    if canonical(rebuilt) != canonical(stored):
        raise ValueError("Frozen objective training/development evidence differs")
    holdout = load_manifest(holdout) if isinstance(holdout, Path) else parse_manifest(holdout)
    if holdout["game"] != rebuilt["game"]:
        raise ValueError("Visual objective game scope differs")
    prior = {r["session"] for key in ("training", "development") for r in rebuilt[key]["recordings"]}
    if prior & {s["id"] for s in holdout["sessions"]}:
        raise ValueError("Visual objective session split overlap")
    rows, metadata = _dataset(source, holdout["sessions"])
    _disjoint(rebuilt["training"], metadata)
    _disjoint(rebuilt["development"], metadata)
    results = []
    for index, objective in enumerate(rebuilt["objectives"]):
        labeled = _labeled(rows, index)
        metrics = _metrics(objective["cue"], labeled, index)
        results.append(dict(target=objective["target"], cue=objective["cue"],
                            labels=len(labeled), metrics=metrics,
                            validated=objective["accepted"] and qualifies(metrics)))
    return dict(artifact=ident, game=rebuilt["game"], holdout=metadata,
                results=results, holdout_evaluated=True, label_source="operator_annotation",
                native_authority=False, causal=False, promotion=False)
