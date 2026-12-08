"""Bounded visual anchors for declarative object-relative pointer skills.

The locator is deliberately simple: connected quantized-color regions in a
small thumbnail. A missing or ambiguous anchor never resolves to an action.
"""
from dataclasses import dataclass, replace
from io import BytesIO

from PIL import Image

from .actions import ExtendedAction


@dataclass(frozen=True)
class Region:
    color: tuple[int, int, int]
    cells: int
    point: tuple[float, float]
    valid: bool = True


def regions(obs):
    with Image.open(BytesIO(obs.png)) as image:
        image = image.convert("RGB")
        image.thumbnail((32, 24), Image.Resampling.NEAREST)
        w, h = image.size
        colors = [tuple(v // 32 for v in image.getpixel((x, y)))
                  for y in range(h) for x in range(w)]
    visited = set()
    result = []
    for index, color in enumerate(colors):
        if index in visited:
            continue
        visited.add(index)
        todo = [index]
        region = []
        while todo:
            pos = todo.pop()
            x, y = pos % w, pos // w
            region.append((x, y))
            for nx, ny in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                if 0 <= nx < w and 0 <= ny < h:
                    neighbor = ny*w + nx
                    if neighbor not in visited and colors[neighbor] == color:
                        visited.add(neighbor)
                        todo.append(neighbor)
        if 3 <= len(region) <= w*h//2:
            cx = sum(x for x, _ in region) / len(region)
            cy = sum(y for _, y in region) / len(region)
            x, y = min(region, key=lambda p: ((p[0]-cx)**2+(p[1]-cy)**2, p))
            result.append(Region(color, len(region), ((x+.5)/w, (y+.5)/h)))
    # A thumbnail representative may round onto an adjacent original pixel.
    # Retain such regions for ambiguity detection, but do not dispatch to them.
    samples = obs.pixels(tuple(r.point for r in result)) if result else ()
    checked = [replace(r, valid=tuple(v//32 for v in sample) == r.color)
               for r, sample in zip(result, samples)]
    return tuple(sorted(checked, key=lambda r: (-r.cells, r.point)))


@dataclass(frozen=True)
class Anchor:
    color: tuple[int, int, int]
    min_cells: int = 3
    max_cells: int = 384

    def __post_init__(self):
        if (type(self.color) is not tuple or len(self.color) != 3 or
                any(type(v) is not int or not 0 <= v <= 7 for v in self.color)):
            raise ValueError("Invalid quantized anchor color")
        if (type(self.min_cells) is not int or type(self.max_cells) is not int or
                not 3 <= self.min_cells <= self.max_cells <= 384):
            raise ValueError("Invalid anchor area")

    def to_dict(self):
        return dict(color=list(self.color), min_cells=self.min_cells, max_cells=self.max_cells)

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, dict) or set(raw) != {"color", "min_cells", "max_cells"} or not isinstance(raw["color"], list):
            raise ValueError("Invalid anchor fields")
        return cls(tuple(raw["color"]), raw["min_cells"], raw["max_cells"])

    def locate(self, visible):
        matches = [r for r in visible if r.color == self.color and self.min_cells <= r.cells <= self.max_cells]
        return matches[0].point if len(matches) == 1 and matches[0].valid else None


@dataclass(frozen=True)
class RelativeSkill:
    """V4: a single click/drag at one/two uniquely located region cells.

    The action property is a scope-only template, never a dispatch target.
    Resolution produces an ordinary validated ExtendedAction.
    """
    target: Anchor
    action: ExtendedAction
    end_target: Anchor | None = None

    def __post_init__(self):
        if not isinstance(self.target, Anchor) or not isinstance(self.action, ExtendedAction):
            raise ValueError("Invalid relative skill")
        if (self.action.kind not in ("click", "drag") or self.action.point != (0., 0.) or
                ExtendedAction.parse(self.action.to_dict()) != self.action):
            raise ValueError("Invalid relative action template")
        if self.action.kind == "drag":
            if not isinstance(self.end_target, Anchor) or self.action.end != (1., 1.) or self.target == self.end_target:
                raise ValueError("Drag requires distinct anchors")
        elif self.end_target is not None:
            raise ValueError("Click cannot have an end anchor")

    def to_dict(self):
        action = self.action.to_dict()
        del action["point"]
        action.pop("end", None)
        raw = dict(schema_version=4, target=self.target.to_dict(), action=action)
        if self.end_target is not None:
            raw["end_target"] = self.end_target.to_dict()
        return raw

    @classmethod
    def parse(cls, raw):
        if (not isinstance(raw, dict) or type(raw.get("schema_version")) is not int or
                raw["schema_version"] != 4 or set(raw) not in
                ({"schema_version", "target", "action"}, {"schema_version", "target", "action", "end_target"})):
            raise ValueError("Invalid relative skill fields")
        action = raw["action"]
        if not isinstance(action, dict):
            raise ValueError("Invalid relative action")
        kind = action.get("kind")
        if kind == "click" and set(action) == {"kind", "button"} and "end_target" not in raw:
            template = ExtendedAction.parse(dict(action, point=[0, 0]))
            return cls(Anchor.parse(raw["target"]), template)
        if kind == "drag" and set(action) == {"kind", "button", "duration_ms"} and "end_target" in raw:
            template = ExtendedAction.parse(dict(action, point=[0, 0], end=[1, 1]))
            return cls(Anchor.parse(raw["target"]), template, Anchor.parse(raw["end_target"]))
        raise ValueError("Invalid relative action fields")

    def resolve(self, obs, *, visible=None):
        visible = regions(obs) if visible is None else visible
        point = self.target.locate(visible)
        if point is None:
            return None
        raw = dict(self.action.to_dict(), point=point)
        if self.end_target is not None:
            end = self.end_target.locate(visible)
            if end is None or end == point:
                return None
            raw["end"] = end
        return ExtendedAction.parse(raw)

    def matches(self, obs):
        return self.resolve(obs) is not None

    @classmethod
    def from_action(cls, obs, action, *, visible=None):
        """Propose an anchor only when the executed action equals its resolution."""
        if not isinstance(action, ExtendedAction) or action.kind not in ("click", "drag"):
            return None
        visible = regions(obs) if visible is None else visible
        def anchor(point):
            match = next((r for r in visible if r.point == point), None)
            if match is None:
                return None
            descriptor = Anchor(match.color)
            return descriptor if descriptor.locate(visible) == point else None
        start = anchor(action.point)
        end = anchor(action.end) if action.kind == "drag" else None
        if start is None or (action.kind == "drag" and (end is None or end == start)):
            return None
        raw = dict(action.to_dict(), point=[0, 0])
        if end:
            raw["end"] = [1, 1]
        skill = cls(start, ExtendedAction.parse(raw), end)
        return skill if skill.resolve(obs, visible=visible) == action else None
