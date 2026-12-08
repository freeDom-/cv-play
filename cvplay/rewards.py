"""Bounded visual reward-cue discovery from disjoint native-labeled recordings."""
from contextlib import closing
from dataclasses import dataclass
from io import BytesIO
import hashlib
import json
import math
import re
import time
import uuid

from PIL import Image

from .core import MAX_FRAME_BYTES
from .demo import PROBES
from .storage import canonical

MAX_SESSIONS = 16
MAX_TRANSITIONS = 256
MAX_DATASET_BYTES = 128 * 1024 * 1024
ID = re.compile(r"[0-9a-f]{32}")
DIGEST = re.compile(r"[0-9a-f]{64}")


def _frame(path, expected=None, *, budget=None):
    limit = min(MAX_FRAME_BYTES,budget[0]) if budget is not None else MAX_FRAME_BYTES
    with path.open("rb") as fp:
        data = fp.read(limit+1)
    if len(data) > limit:
        raise ValueError("Reward frame or dataset exceeds byte limit")
    if budget is not None:
        budget[0] -= len(data)
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Reward recording frame hash mismatch")
    with Image.open(BytesIO(data)) as im:
        if im.format != "PNG" or not 1 <= im.width <= 1280 or not 1 <= im.height <= 960:
            raise ValueError("Invalid reward frame dimensions or format")
        rgb = im.convert("RGB")
        decoded = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode()+rgb.tobytes()).hexdigest()
        pixels = tuple(rgb.getpixel((round(x*(rgb.width-1)), round(y*(rgb.height-1)))) for x,y in PROBES)
    return decoded, pixels


@dataclass(frozen=True)
class Transition:
    pair: tuple[str, str]
    before: tuple
    after: tuple
    positive: bool


@dataclass(frozen=True)
class RewardRule:
    """One bounded transition predicate, not a native reward or terminal detector."""
    probe: int
    color: tuple[int, int, int] | None = None

    def __post_init__(self):
        if type(self.probe) is not int or not 0 <= self.probe < len(PROBES):
            raise ValueError("Invalid reward probe")
        if self.color is not None and (type(self.color) is not tuple or len(self.color) != 3
                                       or any(type(v) is not int or not 0 <= v <= 255 for v in self.color)):
            raise ValueError("Invalid reward color")

    def predict(self, before, after):
        old, new = before[self.probe], after[self.probe]
        return old != new and (self.color is None or new == self.color)

    def to_dict(self):
        return dict(schema_version=1, probe=self.probe,
                    color=list(self.color) if self.color is not None else None)

    @classmethod
    def parse(cls, raw):
        if (not isinstance(raw,dict) or set(raw) != {"schema_version","probe","color"}
                or type(raw["schema_version"]) is not int or raw["schema_version"] != 1
                or (raw["color"] is not None and not isinstance(raw["color"],list))):
            raise ValueError("Invalid reward rule schema")
        return cls(raw["probe"], tuple(raw["color"]) if raw["color"] is not None else None)


def _session_ids(ids):
    if (not isinstance(ids,(tuple,list)) or not 1 <= len(ids) <= MAX_SESSIONS
            or any(not isinstance(s,str) or not ID.fullmatch(s) for s in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Expected 1–16 distinct recording session IDs")
    return tuple(ids)


def _dataset(profile, ids):
    unique = {}
    counts = dict(native=0, excluded=0, duplicates=0)
    with closing(profile.connect()) as db:
        rows = db.execute("SELECT session,before_hash,after_hash,reward,reward_source FROM evidence WHERE session IN ("
                          + ",".join("?" for _ in ids) + ") ORDER BY session,step LIMIT ?",
                          (*ids,MAX_TRANSITIONS+1)).fetchall()
    if len(rows) > MAX_TRANSITIONS:
        raise ValueError("Reward dataset exceeds transition limit")
    if set(ids) != {row[0] for row in rows}:
        raise ValueError("Recording has no evidence")
    cache = {}
    budget = [MAX_DATASET_BYTES]
    for session, before, after, reward, source in rows:
        if source != "native" or reward is None:
            counts["excluded"] += 1
            continue
        if not isinstance(reward,(int,float)) or not math.isfinite(reward):
            raise ValueError("Invalid recorded reward")
        counts["native"] += 1
        frames = []
        for digest in (before,after):
            if not isinstance(digest,str) or not DIGEST.fullmatch(digest):
                raise ValueError("Invalid reward recording frame identifier")
            key = (session,digest)
            if key not in cache:
                cache[key] = _frame(profile.root/"sessions"/session/(digest+".png"),digest,budget=budget)
            frames.append(cache[key])
        (a,pixels_a),(b,pixels_b) = frames
        transition = Transition((a,b),pixels_a,pixels_b,reward>0)
        if transition.pair in unique:
            if unique[transition.pair].positive != transition.positive:
                raise ValueError("Identical visual transitions have contradictory native labels")
            counts["duplicates"] += 1
        else:
            unique[transition.pair] = transition
    counts["frame_bytes"] = MAX_DATASET_BYTES-budget[0]
    result = list(unique.values())
    if sum(t.positive for t in result) < 2 or sum(not t.positive for t in result) < 2:
        raise ValueError("Need at least two unique positive and two nonpositive native transitions per split")
    return result, counts


def _metrics(rule, samples):
    tp=tn=fp=fn=0
    for sample in samples:
        predicted = rule.predict(sample.before,sample.after)
        if predicted and sample.positive:
            tp += 1
        elif not predicted and not sample.positive:
            tn += 1
        elif predicted:
            fp += 1
        else:
            fn += 1
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2)


def _fit(samples):
    rules = [RewardRule(i) for i in range(len(PROBES))]
    for i in range(len(PROBES)):
        colors = sorted({t.after[i] for t in samples if t.positive and t.before[i] != t.after[i]})
        rules.extend(RewardRule(i,color) for color in colors)
    # Stable ties favor the simpler change-only predicate.
    return max(rules,key=lambda r:_metrics(r,samples)["balanced_accuracy"])


class RewardStore:
    """Immutable offline validation reports; no champion/evidence mutation."""
    def __init__(self, profile):
        self.profile = profile
        with closing(profile.connect()) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS reward_reports (id TEXT PRIMARY KEY, created REAL NOT NULL, report TEXT NOT NULL)")

    def discover(self, development, holdout):
        development,holdout = _session_ids(development),_session_ids(holdout)
        if set(development)&set(holdout):
            raise ValueError("Development and holdout sessions must be disjoint")
        dev,dev_counts = _dataset(self.profile,development)
        rule = _fit(dev)
        test,test_counts = _dataset(self.profile,holdout)
        if {t.pair for t in dev}&{t.pair for t in test}:
            raise ValueError("Development and holdout contain identical decoded transitions")
        training,validation = _metrics(rule,dev),_metrics(rule,test)
        passed = all(m["fp"] == m["fn"] == 0 for m in (training,validation))
        ident = uuid.uuid4().hex
        report = dict(id=ident,rule=rule.to_dict(),passed=passed,reward_source="visual_proxy",
                      objective="positive_native_reward_classification",development=list(development),
                      holdout=list(holdout),development_counts=dev_counts,holdout_counts=test_counts,
                      development_metrics=training,holdout_metrics=validation,
                      development_pairs=[list(t.pair) for t in dev],holdout_pairs=[list(t.pair) for t in test])
        with closing(self.profile.connect()) as db, db:
            db.execute("INSERT INTO reward_reports VALUES (?,?,?)",(ident,time.time(),canonical(report)))
        return report

    def get(self, ident):
        if not isinstance(ident,str) or not ID.fullmatch(ident):
            raise ValueError("Invalid reward report ID")
        with closing(self.profile.connect()) as db:
            row = db.execute("SELECT report FROM reward_reports WHERE id=?",(ident,)).fetchone()
        if row is None:
            raise ValueError("Unknown reward report")
        return json.loads(row[0])

    def list(self):
        with closing(self.profile.connect()) as db:
            rows = db.execute("SELECT report FROM reward_reports ORDER BY created DESC LIMIT 100").fetchall()
        return [json.loads(row[0]) for row in rows]

    def predict(self, ident, before, after):
        report = self.get(ident)
        if report["passed"] is not True:
            raise ValueError("Reward rule did not pass holdout validation")
        rule = RewardRule.parse(report["rule"])
        _,a = _frame(before)
        _,b = _frame(after)
        return dict(report=ident,reward=float(rule.predict(a,b)),terminal=None,reward_source="visual_proxy")
