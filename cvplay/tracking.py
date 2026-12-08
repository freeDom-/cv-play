"""Conservative, session-local visual identities and descriptive scene state.

Identity is a hypothesis, never an action permission or a verified game rule.
Ambiguous associations are withheld, not resolved by arbitrary object order.
"""
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
import math
import re

from PIL import Image

from .core import Observation, MAX_FRAME_BYTES
from .perception import Scene, VisualObject, LocalPerception, relationships
from .temporal import _events, _time, MAX_DATA_BYTES

MAX_TRACKS = 64
MAX_SAMPLES = 256
MAX_RELATIONS = 128
MAX_GAP_SECONDS = 5.
MIN_VELOCITY_DT = .01
MAX_MISSED = 2
MIN_CONFIDENCE = .5
MAX_DISTANCE = .20
AMBIGUITY_MARGIN = .035
MAX_AREA_CHANGE = .08
SESSION = re.compile(r"[a-f0-9]{32}")
FRAME = re.compile(r"[a-f0-9]{64}\.png")


@dataclass(frozen=True)
class Track:
    identity: int
    obj: VisualObject
    last_seen: float
    velocity: tuple[float, float] = (0., 0.)
    missed: int = 0
    hits: int = 1

    def describe(self):
        return dict(id=self.identity, object=self.obj.describe(), last_seen=self.last_seen,
                    velocity=list(self.velocity) if self.hits>1 and not self.missed else None,
                    missed=self.missed, sightings=self.hits,
                    status="unobserved" if self.missed else "visible",
                    identity_kind="tentative" if self.hits<2 or self.missed else "associated")


def _distance(track,obj,elapsed):
    if (track.obj.label!=obj.label or track.obj.color!=obj.color or
            abs(track.obj.area-obj.area)>MAX_AREA_CHANGE):
        return None
    gap=elapsed-track.last_seen
    if gap>MAX_GAP_SECONDS:
        return None
    dt=min(gap,1.)
    predicted=tuple(max(0.,min(1.,p+v*dt)) for p,v in zip(track.obj.point,track.velocity))
    d=math.dist(predicted,obj.point)
    return d if d<=MAX_DISTANCE else None


class ObjectTracker:
    """Bounded mutual-nearest assignment with motion prediction and abstention."""
    def __init__(self):
        self.tracks={}
        self.backend=None
        self.last_elapsed=None
        self.next_identity=1
        self.samples=0

    def update(self,scene,elapsed):
        elapsed=_time(elapsed)
        if not isinstance(scene,Scene):
            raise ValueError("Expected validated scene")
        if self.backend is not None and self.backend!=scene.backend:
            raise ValueError("Cannot mix tracking perception backends")
        if self.last_elapsed is not None and elapsed<=self.last_elapsed:
            raise ValueError("Tracking timestamps must strictly increase")
        if self.samples>=MAX_SAMPLES:
            raise ValueError("Tracking sample budget exhausted")
        confident=[(i,o) for i,o in enumerate(scene.objects) if o.confidence>=MIN_CONFIDENCE]
        costs={}
        for ident,track in self.tracks.items():
            for i,obj in confident:
                distance=_distance(track,obj,elapsed)
                if distance is not None:
                    costs[ident,i]=distance
        by_track={ident:sorted((cost,i) for (tid,i),cost in costs.items() if tid==ident)
                  for ident in self.tracks}
        by_object={i:sorted((cost,tid) for (tid,j),cost in costs.items() if j==i)
                   for i,_ in confident}
        def decisive(options):
            return bool(options) and (len(options)==1 or options[1][0]-options[0][0]>AMBIGUITY_MARGIN)
        matched={}
        for ident,options in by_track.items():
            if decisive(options):
                i=options[0][1]
                reverse=by_object[i]
                if decisive(reverse) and reverse[0][1]==ident:
                    matched[i]=ident
        new_tracks={}
        lost=[]
        for ident,track in self.tracks.items():
            if ident in matched.values():
                continue
            if track.missed>=MAX_MISSED or elapsed-track.last_seen>MAX_GAP_SECONDS:
                lost.append(ident)
            else:
                new_tracks[ident]=replace(track,missed=track.missed+1)
        bindings={}
        uncertain=[]
        reserved=len(matched)
        for i,obj in confident:
            if i in matched:
                ident=matched[i]
                old=self.tracks[ident]
                dt=elapsed-old.last_seen
                velocity=(tuple(max(-1.,min(1.,(p-q)/dt)) for p,q in zip(obj.point,old.obj.point))
                          if dt>=MIN_VELOCITY_DT else old.velocity)
                reserved-=1
                new_tracks[ident]=Track(ident,obj,elapsed,velocity,0,old.hits+1)
                bindings[i]=ident
            elif by_object[i] or len(new_tracks)+reserved>=MAX_TRACKS:
                uncertain.append(i)
            else:
                ident=self.next_identity
                self.next_identity+=1
                new_tracks[ident]=Track(ident,obj,elapsed)
                bindings[i]=ident
        uncertain.extend(i for i,o in enumerate(scene.objects) if o.confidence<MIN_CONFIDENCE)
        self.tracks=new_tracks
        self.backend=scene.backend
        self.last_elapsed=elapsed
        self.samples+=1
        relations=[dict(a=bindings[r["a"]],relation=r["relation"],b=bindings[r["b"]])
                   for r in relationships(scene) if r["a"] in bindings and r["b"] in bindings]
        return dict(frame=scene.frame,elapsed=elapsed,backend=scene.backend,
                    tracks=[t.describe() for _,t in sorted(new_tracks.items())],
                    bindings=[dict(object=i,id=ident) for i,ident in sorted(bindings.items())],
                    uncertain_objects=sorted(uncertain),expired_ids=sorted(lost),
                    relationships=relations[:MAX_RELATIONS],relationships_truncated=len(relations)>MAX_RELATIONS,
                    identity_verified=False)


def state_features(scene):
    """Fixed bounded descriptive features, independent of track IDs and layout."""
    if not isinstance(scene,Scene):
        raise ValueError("Expected validated scene")
    groups={}
    for obj in scene.objects:
        if obj.confidence<MIN_CONFIDENCE:
            continue
        key=(obj.label,obj.color)
        groups[key]=groups.get(key,0)+1
    return tuple((label,color,count) for (label,color),count in sorted(groups.items(),key=lambda kv:(kv[0][0],kv[0][1] or ())))


def analyze_tracking(root,session):
    """Read completed recording frames, with bounded local processing and no writes."""
    if not isinstance(session,str) or not SESSION.fullmatch(session):
        raise ValueError("Invalid tracking session")
    directory=Path(root)/"sessions"/session
    if any(p.is_symlink() for p in (Path(root),directory.parent,directory,directory/"events.jsonl")):
        raise ValueError("Tracking requires local recording files")
    tracker=ObjectTracker()
    detector=LocalPerception()
    rows=[]
    cache={}
    budget=MAX_DATA_BYTES
    pending=None
    terminal=False
    initialized=False
    ended=False
    previous=-1.
    last_kind=None
    def add(name,elapsed):
        nonlocal budget
        if not isinstance(name,str) or not FRAME.fullmatch(name):
            raise ValueError("Invalid tracking frame name")
        if name not in cache:
            path=directory/name
            if path.is_symlink():
                raise ValueError("Tracking frame cannot be a symlink")
            limit=min(MAX_FRAME_BYTES,budget)
            with path.open("rb") as fp:
                raw=fp.read(limit+1)
            if len(raw)>limit:
                raise ValueError("Tracking frame budget exceeded")
            budget-=len(raw)
            obs=Observation(raw,0)
            if obs.digest+".png"!=name:
                raise ValueError("Tracking frame checksum mismatch")
            with Image.open(BytesIO(raw)) as im:
                if im.format!="PNG" or im.mode!="RGB" or not 1<=im.width<=1280 or not 1<=im.height<=960:
                    raise ValueError("Invalid tracking image")
            cache[name]=detector.perceive(obs)
        # Multiple event timestamps can coincide; preserve event order without
        # inventing a speed for a zero-duration interval.
        if rows and elapsed==rows[-1]["elapsed"]:
            if rows[-1]["frame"]==cache[name].frame:
                return
            raise ValueError("Distinct tracking frames have identical timestamps")
        rows.append(tracker.update(cache[name],elapsed))
    steps=0
    passive=0
    for event in _events(directory/"events.jsonl"):
        kind=event["event"]
        elapsed=_time(event.get("elapsed"))
        if ended or elapsed<previous:
            raise ValueError("Invalid tracking event order")
        previous=elapsed
        if kind=="initial_observation":
            if initialized:
                raise ValueError("Duplicate tracking initial observation")
            initialized=True
            terminal=event.get("terminal",False)
            if type(terminal) is not bool:
                raise ValueError("Invalid tracking terminal flag")
            add(event.get("frame"),elapsed)
        elif kind=="action_request":
            if not initialized or pending is not None or terminal or type(event.get("step")) is not int or event["step"]!=steps:
                raise ValueError("Invalid tracking action sequence")
            pending=steps
            passive=0
            add(event.get("before"),elapsed)
        elif kind=="action_result":
            if pending is None or type(event.get("step")) is not int or event["step"]!=pending:
                raise ValueError("Unpaired tracking action")
            terminal=event.get("terminal",False)
            if type(terminal) is not bool:
                raise ValueError("Invalid tracking terminal flag")
            add(event.get("after"),elapsed)
            pending=None
            steps+=1
        elif kind=="temporal_sample":
            if (not initialized or pending is not None or terminal or not steps or passive>=4 or
                    type(event.get("step")) is not int or event["step"]!=steps-1):
                raise ValueError("Unpaired tracking passive sample")
            passive+=1
            add(event.get("frame"),elapsed)
        elif kind in ("session_end","session_error"):
            ended=True
            if kind=="session_end" and pending is None and (type(event.get("steps")) is not int or
                    event["steps"]!=steps or event.get("terminal") is not terminal):
                raise ValueError("Tracking session totals differ")
        last_kind=kind
    if not initialized or pending is not None or last_kind!="session_end":
        raise ValueError("Tracking requires a completed recording")
    return dict(schema_version=1,session=session,samples=rows,frame_bytes=MAX_DATA_BYTES-budget,
                backend="local-regions",identity_verified=False,causal=False,promotion=False)
