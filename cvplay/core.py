"""Game-independent observation, action and decision contracts."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from .actions import ExtendedAction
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
    def from_image(cls, image: Image.Image) -> Observation:
        image = image.convert("RGB")
        image.thumbnail((1280, 960))
        buffer = BytesIO()
        image.save(buffer, format="PNG")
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

    def __post_init__(self) -> None:
        if not isinstance(self.action, Action):
            raise ValueError("Declarative skills require a legacy key tap")
        if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in (self.x, self.y)):
            raise ValueError("Invalid normalized coordinates")
        if len(self.rgb) != 3 or any(type(v) is not int or not 0 <= v <= 255 for v in self.rgb):
            raise ValueError("Invalid RGB")
        if type(self.tolerance) is not int or not 0 <= self.tolerance <= 64:
            raise ValueError("Invalid tolerance")

    def matches(self, obs: Observation) -> bool:
        return all(abs(a - b) <= self.tolerance for a, b in zip(obs.pixel(self.x, self.y), self.rgb))

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "rgb": list(self.rgb), "tolerance": self.tolerance, "key": self.action.key}

    @classmethod
    def parse(cls, raw: dict) -> Skill:
        if not isinstance(raw, dict) or set(raw) != {"x", "y", "rgb", "tolerance", "key"}:
            raise ValueError("Invalid skill fields")
        if not isinstance(raw["rgb"], list):
            raise ValueError("Expected RGB array")
        return cls(raw["x"], raw["y"], tuple(raw["rgb"]), raw["tolerance"], Action(raw["key"]))


@dataclass(frozen=True)
class Decision:
    action: Action | ExtendedAction | None
    hypothesis: str = ""
    skill: Skill | None = None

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
        if skill and skill.action != action:
            raise ValueError("Skill must use proposed action")
        return cls(action, hypothesis, skill)


class Model(Protocol):
    def decide(self, obs: Observation, allowed_keys: tuple[str, ...], history: list[dict], goal: str) -> Decision: ...
