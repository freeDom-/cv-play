"""Game-independent observation, action and decision contracts."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from .actions import ExtendedAction
    from .relative import RelativeSkill
import hashlib
import math
import re
import time

from PIL import Image

KEY = re.compile(r"(?:[a-z0-9]|up|down|left|right|space|enter|escape|tab|f(?:[1-9]|1[0-2]))\Z")
MAX_FRAME_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class Observation:
    png: bytes
    captured_at: float
    geometry: tuple[int, int, int, int] | None = None

    @classmethod
    def from_image(cls, image: Image.Image, *, fast_png=False) -> Observation:
        image = image.convert("RGB")
        image.thumbnail((1280, 960))
        buffer = BytesIO()
        # Latency-sensitive capture can trade file size for compression time.
        # Leave existing digest-based observations on Pillow's default encoder.
        image.save(buffer, format="PNG", compress_level=1 if fast_png else -1)
        data = buffer.getvalue()
        if len(data) > MAX_FRAME_BYTES:
            raise ValueError("Observation exceeds frame size limit")
        return cls(data, time.monotonic())

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.png).hexdigest()

    def pixel(self, x: float, y: float) -> tuple[int, int, int]:
        return self.pixels(((x, y),))[0]

    def pixels(self, points):
        with Image.open(BytesIO(self.png)) as im:
            im = im.convert("RGB")
            return tuple(im.getpixel((round(x * (im.width - 1)), round(y * (im.height - 1)))) for x, y in points)


@dataclass(frozen=True)
class Action:
    key: str

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not KEY.fullmatch(self.key):
            raise ValueError("Unsupported key")


@dataclass(frozen=True)
class Outcome:
    reward: float | None = None
    terminal: bool = False

    def __post_init__(self) -> None:
        if self.reward is not None and not math.isfinite(self.reward):
            raise ValueError("Non-finite reward")


class Environment(Protocol):
    @property
    def allowed_keys(self) -> tuple[str, ...]: ...
    def observe(self) -> Observation: ...
    def act(self, action: Action | ExtendedAction) -> Outcome: ...
    def reset(self, seed: int) -> None: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class Skill:
    """Generated, deliberately non-Turing-complete perception/action tool."""
    x: float
    y: float
    rgb: tuple[int, int, int]
    tolerance: int
    action: Action
    additional: tuple[Skill, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.action, Action):
            raise ValueError("Declarative skills require a legacy key tap")
        if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in (self.x, self.y)):
            raise ValueError("Invalid normalized coordinates")
        if len(self.rgb) != 3 or any(type(v) is not int or not 0 <= v <= 255 for v in self.rgb):
            raise ValueError("Invalid RGB")
        if type(self.tolerance) is not int or not 0 <= self.tolerance <= 64:
            raise ValueError("Invalid tolerance")
        if (type(self.additional) is not tuple or len(self.additional) > 15 or
                any(not isinstance(p, Skill) or p.additional or p.action != self.action
                    for p in self.additional)):
            raise ValueError("Invalid composite predicates")

    def matches(self, obs: Observation) -> bool:
        predicates = (self,) + self.additional
        pixels = obs.pixels(tuple((p.x, p.y) for p in predicates))
        return all(all(abs(a-b) <= p.tolerance for a,b in zip(pixel,p.rgb))
                   for p,pixel in zip(predicates,pixels))

    def to_dict(self) -> dict:
        if self.additional:
            return {"schema_version": 2, "all": [
                {"x": p.x, "y": p.y, "rgb": list(p.rgb), "tolerance": p.tolerance}
                for p in (self,) + self.additional], "key": self.action.key}
        return {"x": self.x, "y": self.y, "rgb": list(self.rgb), "tolerance": self.tolerance, "key": self.action.key}

    @classmethod
    def parse(cls, raw: dict) -> Skill | RelativeSkill:
        if isinstance(raw, dict) and raw.get("schema_version") == 4:
            from .relative import RelativeSkill
            return RelativeSkill.parse(raw)
        if isinstance(raw, dict) and raw.get("schema_version") == 3:
            return ExtendedSkill.parse(raw)
        if isinstance(raw, dict) and set(raw) == {"schema_version", "all", "key"}:
            if type(raw["schema_version"]) is not int or raw["schema_version"] != 2:
                raise ValueError("Unsupported skill schema")
            predicates = raw["all"]
            if not isinstance(predicates, list) or not 2 <= len(predicates) <= 16:
                raise ValueError("Expected 2–16 predicates")
            if any(not isinstance(p, dict) or set(p) != {"x", "y", "rgb", "tolerance"} for p in predicates):
                raise ValueError("Invalid pixel predicate")
            parts = [cls.parse(dict(p, key=raw["key"])) for p in predicates]
            first = parts[0]
            return cls(first.x, first.y, first.rgb, first.tolerance, first.action, tuple(parts[1:]))
        if not isinstance(raw, dict) or set(raw) != {"x", "y", "rgb", "tolerance", "key"}:
            raise ValueError("Invalid skill fields")
        if not isinstance(raw["rgb"], list):
            raise ValueError("Expected RGB array")
        return cls(raw["x"], raw["y"], tuple(raw["rgb"]), raw["tolerance"], Action(raw["key"]))


@dataclass(frozen=True)
class ExtendedSkill(Skill):
    """Version 3: bounded visual conjunction plus one structured action.

    Legacy Skill construction and serialization remain unchanged.
    """
    action: ExtendedAction

    def __post_init__(self):
        from .actions import ExtendedAction
        if not isinstance(self.action, ExtendedAction) or ExtendedAction.parse(self.action.to_dict()) != self.action:
            raise ValueError("Extended skill requires a valid extended action")
        # Reuse the legacy predicate validation without granting key-tap semantics.
        Skill(self.x, self.y, self.rgb, self.tolerance, Action("a"))
        if (type(self.additional) is not tuple or len(self.additional) > 15 or
                any(not isinstance(p, ExtendedSkill) or p.additional or p.action != self.action
                    for p in self.additional)):
            raise ValueError("Invalid composite predicates")

    def to_dict(self):
        return {"schema_version": 3, "all": [
            {"x": p.x, "y": p.y, "rgb": list(p.rgb), "tolerance": p.tolerance}
            for p in (self,) + self.additional], "action": self.action.to_dict()}

    @classmethod
    def parse(cls, raw):
        from .actions import ExtendedAction
        if (not isinstance(raw, dict) or set(raw) != {"schema_version", "all", "action"}
                or type(raw["schema_version"]) is not int or raw["schema_version"] != 3):
            raise ValueError("Invalid extended skill fields")
        predicates = raw["all"]
        if not isinstance(predicates, list) or not 1 <= len(predicates) <= 16:
            raise ValueError("Expected 1–16 predicates")
        action = ExtendedAction.parse(raw["action"])
        parts = []
        for predicate in predicates:
            if not isinstance(predicate, dict) or set(predicate) != {"x", "y", "rgb", "tolerance"} or not isinstance(predicate["rgb"], list):
                raise ValueError("Invalid pixel predicate")
            parts.append(cls(predicate["x"], predicate["y"], tuple(predicate["rgb"]), predicate["tolerance"], action))
        first = parts[0]
        return cls(first.x, first.y, first.rgb, first.tolerance, action, tuple(parts[1:]))


def matching_skills(obs: Observation, skills: list[Skill | RelativeSkill]) -> list[Skill | RelativeSkill]:
    """Batch fixed predicates; localize relative anchors once per frame."""
    from .relative import RelativeSkill, regions
    fixed = [s for s in skills if not isinstance(s, RelativeSkill)]
    visible = regions(obs) if len(fixed) != len(skills) else ()
    points = tuple(dict.fromkeys((p.x, p.y) for s in fixed for p in (s,) + s.additional))
    pixels = dict(zip(points, obs.pixels(points))) if points else {}
    return [s for s in skills if (
        s.resolve(obs, visible=visible) is not None if isinstance(s, RelativeSkill) else
        all(all(abs(a-b) <= p.tolerance for a,b in zip(pixels[p.x,p.y],p.rgb))
            for p in (s,) + s.additional))]


def compact_skills(skills: list[Skill | RelativeSkill]) -> list[Skill | RelativeSkill]:
    """Remove redundant fixed conjunctions and exact relative duplicates, preserving order."""
    from .relative import RelativeSkill
    predicates = [None if isinstance(s, RelativeSkill) else
                  frozenset((p.x,p.y,tuple(p.rgb),p.tolerance) for p in (s,) + s.additional)
                  for s in skills]
    result = []
    for i, s in enumerate(skills):
        if isinstance(s, RelativeSkill):
            if s not in result:
                result.append(s)
        elif not any(
                i != j and predicates[j] is not None and s.action == other.action and
                (predicates[j] < predicates[i] or (predicates[j] == predicates[i] and j < i))
                for j, other in enumerate(skills)):
            result.append(s)
    return result


@dataclass(frozen=True)
class Decision:
    action: Action | ExtendedAction | None
    hypothesis: str = ""
    skill: Skill | RelativeSkill | None = None

    @classmethod
    def parse(cls, raw: dict, allowed_keys: tuple[str, ...]) -> Decision:
        if not isinstance(raw, dict) or not set(raw) <= {"key", "hypothesis", "skill"} or "key" not in raw:
            raise ValueError("Invalid decision fields")
        hypothesis = raw.get("hypothesis", "")
        if not isinstance(hypothesis, str) or len(hypothesis) > 1000:
            raise ValueError("Invalid hypothesis")
        action = Action(raw["key"]) if raw["key"] is not None else None
        if action and action.key not in allowed_keys:
            raise ValueError("Key not authorized")
        skill = Skill.parse(raw["skill"]) if raw.get("skill") is not None else None
        if skill and (not isinstance(skill.action, Action) or skill.action != action):
            raise ValueError("Skill must use proposed action")
        return cls(action, hypothesis, skill)


class Model(Protocol):
    def decide(self, obs: Observation, allowed_keys: tuple[str, ...], history: list[dict], goal: str) -> Decision: ...
