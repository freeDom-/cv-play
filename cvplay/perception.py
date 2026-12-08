"""Bounded visual scene descriptions and conservative retrieval.

Descriptions are observations, not verified mechanics or action permissions.
The local backend describes regions, not real-world object categories.
"""
from dataclasses import dataclass
import math
import re
from typing import Protocol

from .relative import regions

MAX_OBJECTS = 32
MAX_SCENES = 256
LABEL = re.compile(r"[a-z][a-z0-9 _-]{0,47}\Z")


def _number(value, low=0, high=1):
    if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
        raise ValueError("Invalid visual attribute")
    return float(value)


@dataclass(frozen=True)
class VisualObject:
    label: str
    point: tuple[float, float]
    area: float
    confidence: float
    color: tuple[int, int, int] | None = None

    def __post_init__(self):
        if not isinstance(self.label, str) or not LABEL.fullmatch(self.label):
            raise ValueError("Invalid visual label")
        if type(self.point) is not tuple or len(self.point) != 2:
            raise ValueError("Invalid visual point")
        for value in (*self.point, self.area, self.confidence):
            _number(value)
        if self.color is not None and (type(self.color) is not tuple or len(self.color) != 3 or
                                       any(type(v) is not int or not 0 <= v <= 255 for v in self.color)):
            raise ValueError("Invalid visual color")

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, dict) or set(raw) != {"label", "point", "area", "confidence", "color"}:
            raise ValueError("Invalid visual object fields")
        label = raw["label"]
        if not isinstance(label, str) or not LABEL.fullmatch(label):
            raise ValueError("Invalid visual label")
        point = raw["point"]
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError("Invalid visual point")
        color = raw["color"]
        if color is not None and (not isinstance(color, list) or len(color) != 3 or
                                  any(type(v) is not int or not 0 <= v <= 255 for v in color)):
            raise ValueError("Invalid visual color")
        return cls(label, tuple(_number(v) for v in point), _number(raw["area"]),
                   _number(raw["confidence"]), tuple(color) if color is not None else None)

    def describe(self):
        return dict(label=self.label, point=list(self.point), area=self.area,
                    confidence=self.confidence, color=list(self.color) if self.color is not None else None)


@dataclass(frozen=True)
class Scene:
    frame: str
    backend: str
    objects: tuple[VisualObject, ...]

    def __post_init__(self):
        if not isinstance(self.frame, str) or not re.fullmatch(r"[a-f0-9]{64}", self.frame):
            raise ValueError("Invalid frame identifier")
        if self.backend not in ("local-regions", "multimodal"):
            raise ValueError("Invalid perception backend")
        if type(self.objects) is not tuple or len(self.objects) > MAX_OBJECTS or any(
                not isinstance(obj, VisualObject) for obj in self.objects):
            raise ValueError("Invalid visual objects")

    @classmethod
    def parse(cls, raw, frame, backend):
        if not isinstance(raw, dict) or set(raw) != {"objects"}:
            raise ValueError("Invalid visual scene fields")
        objects = raw["objects"]
        if not isinstance(objects, list) or len(objects) > MAX_OBJECTS:
            raise ValueError("Visual object count exceeds limit")
        if not isinstance(frame, str) or not re.fullmatch(r"[a-f0-9]{64}", frame):
            raise ValueError("Invalid frame identifier")
        if backend not in ("local-regions", "multimodal"):
            raise ValueError("Invalid perception backend")
        return cls(frame, backend, tuple(VisualObject.parse(o) for o in objects))

    def describe(self):
        return dict(frame=self.frame, backend=self.backend,
                    objects=[o.describe() for o in self.objects],
                    confidence_kind="region_pixel_agreement" if self.backend == "local-regions" else "unverified_model_estimate",
                    relationships=relationships(self))


class Perception(Protocol):
    def perceive(self, obs) -> Scene: ...


class LocalPerception:
    def perceive(self, obs):
        from PIL import Image
        from io import BytesIO
        with Image.open(BytesIO(obs.png)) as im:
            im.thumbnail((32, 24), Image.Resampling.NEAREST)
            cells = im.width * im.height
        objects = []
        for region in regions(obs):
            if not region.valid:
                continue
            objects.append(dict(label="region", point=list(region.point),
                                area=region.cells/cells, confidence=1.0,
                                color=[v*32+16 for v in region.color]))
        return Scene.parse({"objects": objects[:MAX_OBJECTS]}, obs.digest, "local-regions")


def relationships(scene, *, margin=.08):
    """Report only separated spatial relations; no causal claims."""
    margin = _number(margin, .01, .5)
    result = []
    for i, a in enumerate(scene.objects):
        for j, b in enumerate(scene.objects[i+1:], i+1):
            if a.confidence < .5 or b.confidence < .5:
                continue
            dx, dy = b.point[0]-a.point[0], b.point[1]-a.point[1]
            if abs(dx) >= margin:
                result.append(dict(a=i, relation="left_of" if dx > 0 else "right_of", b=j))
            if abs(dy) >= margin:
                result.append(dict(a=i, relation="above" if dy > 0 else "below", b=j))
    return result


def similarity(a, b, *, ignore_color=False):
    """Symmetric approximate match of confident objects with relative geometry.

    Translation, modest size changes, and distractors are tolerated. Ambiguous
    duplicate labels are not treated as evidence of state identity.
    """
    if a.backend != b.backend:
        return 0.0
    left = [o for o in a.objects if o.confidence >= .5]
    right = [o for o in b.objects if o.confidence >= .5]
    if not left or not right:
        return 0.0
    def key(obj):
        return (obj.label, None if ignore_color else obj.color)
    groups_a = {key(o): [p for p in left if key(p) == key(o)] for o in left}
    groups_b = {key(o): [p for p in right if key(p) == key(o)] for o in right}
    pairs = [(items[0], groups_b[k][0]) for k, items in groups_a.items()
             if len(items) == 1 and len(groups_b.get(k, ())) == 1
             and abs(items[0].area-groups_b[k][0].area) <= .08]
    if not pairs:
        return 0.0
    dx = sum(y.point[0]-x.point[0] for x,y in pairs)/len(pairs)
    dy = sum(y.point[1]-x.point[1] for x,y in pairs)/len(pairs)
    aligned = sum(abs(y.point[0]-x.point[0]-dx) <= .08 and
                  abs(y.point[1]-x.point[1]-dy) <= .08 for x,y in pairs)
    return 2*aligned/(len(left)+len(right))


class SceneIndex:
    """Bounded, scope-local observation retrieval; never promotes policies."""
    def __init__(self):
        self._scenes = {}

    def add(self, scene):
        scene = Scene.parse({"objects": [o.describe() for o in scene.objects]}, scene.frame, scene.backend)
        key = (scene.backend, scene.frame)
        if key not in self._scenes and len(self._scenes) >= MAX_SCENES:
            self._scenes.pop(next(iter(self._scenes)))
        self._scenes[key] = scene

    def search(self, scene, *, limit=5, minimum=.6, ignore_color=False):
        if type(limit) is not int or not 1 <= limit <= 16:
            raise ValueError("Invalid scene result limit")
        minimum = _number(minimum, .01, 1)
        ranked = [(similarity(scene, candidate, ignore_color=ignore_color), candidate)
                  for candidate in self._scenes.values()]
        ranked.sort(key=lambda pair: (-pair[0], pair[1].frame))
        return [(score, candidate) for score, candidate in ranked[:limit] if score >= minimum]
