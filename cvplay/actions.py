"""Versioned, bounded action proposals. No persistent input-down state."""
from dataclasses import dataclass
import json
from .core import Action, Decision, ExtendedSkill

KINDS = ("hold", "chord", "move", "click", "scroll", "drag")
BUTTONS = ("left", "right", "middle")


def _point(value):
    if not isinstance(value, (tuple, list)) or len(value) != 2 or any(
            type(v) not in (int, float) or not 0 <= v <= 1 for v in value):
        raise ValueError("Invalid normalized point")
    return tuple(float(v) for v in value)


def _duration(value):
    if type(value) is not int or not 25 <= value <= 1000:
        raise ValueError("Duration must be 25–1000 ms")
    return value


@dataclass(frozen=True)
class ExtendedAction:
    kind: str
    keys: tuple[str, ...] = ()
    point: tuple[float, float] | None = None
    end: tuple[float, float] | None = None
    button: str | None = None
    duration_ms: int | None = None
    ticks: int | None = None

    def to_dict(self):
        result = {"kind": self.kind}
        for name in ("keys", "point", "end", "button", "duration_ms", "ticks"):
            value = getattr(self, name)
            if value is not None and value != ():
                result[name] = list(value) if isinstance(value, tuple) else value
        return result

    @property
    def key(self):
        # Preserve the legacy string grouping field without confusing a hold with a tap.
        return "action-v2:" + json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, dict) or type(raw.get("kind")) is not str:
            raise ValueError("Invalid action object")
        kind = raw["kind"]
        fields = {"hold": {"keys", "duration_ms"}, "chord": {"keys", "duration_ms"},
                  "move": {"point"}, "click": {"point", "button"}, "scroll": {"point", "ticks"},
                  "drag": {"point", "end", "button", "duration_ms"}}
        if kind not in fields or set(raw) != fields[kind] | {"kind"}:
            raise ValueError("Invalid action fields")
        values = dict(raw)
        if "keys" in raw:
            keys = raw["keys"]
            if not isinstance(keys, (list, tuple)) or not (len(keys) == 1 if kind == "hold" else 2 <= len(keys) <= 3):
                raise ValueError("Invalid chord or hold keys")
            values["keys"] = tuple(Action(k).key for k in keys)
            if len(set(values["keys"])) != len(keys) or "f12" in keys:
                raise ValueError("Duplicate or reserved key")
        for name in ("point", "end"):
            if name in raw:
                values[name] = _point(raw[name])
        if "button" in raw and raw["button"] not in BUTTONS:
            raise ValueError("Invalid mouse button")
        if "duration_ms" in raw:
            values["duration_ms"] = _duration(raw["duration_ms"])
        if "ticks" in raw and (type(raw["ticks"]) is not int or not 1 <= abs(raw["ticks"]) <= 3):
            raise ValueError("Invalid scroll ticks")
        return cls(**values)


@dataclass(frozen=True)
class ActionCapabilities:
    keys: tuple[str, ...]
    extended: tuple[str, ...] = ()
    buttons: tuple[str, ...] = ()

    def __post_init__(self):
        if not all(isinstance(v, tuple) for v in (self.keys, self.extended, self.buttons)):
            raise ValueError("Capabilities must use immutable tuples")
        if any(Action(k).key == "f12" for k in self.keys) or len(set(self.keys)) != len(self.keys):
            raise ValueError("Duplicate or reserved key")
        if (any(k not in KINDS for k in self.extended) or any(b not in BUTTONS for b in self.buttons)
                or len(set(self.extended)) != len(self.extended) or len(set(self.buttons)) != len(self.buttons)):
            raise ValueError("Invalid action capabilities")
        if (any(k in self.extended for k in ("click", "drag")) and not self.buttons
                or "hold" in self.extended and not self.keys
                or "chord" in self.extended and len(self.keys) < 2):
            raise ValueError("Invalid action capabilities")

    def describe(self):
        return {"version": 2, "keys": list(self.keys), "extended": list(self.extended),
                "buttons": list(self.buttons), "max_duration_ms": 1000, "max_chord_keys": 3,
                "max_scroll_ticks": 3, "coordinates": "normalized captured client area"}

    def authorize(self, action):
        if isinstance(action, Action):
            if action.key not in self.keys:
                raise ValueError("Action outside environment allowlist")
        elif isinstance(action, ExtendedAction):
            # Reparse even directly constructed instances; never trust a model object.
            if ExtendedAction.parse(action.to_dict()) != action or action.kind not in self.extended:
                raise ValueError("Action capability not authorized")
            if any(k not in self.keys for k in action.keys) or (action.button and action.button not in self.buttons):
                raise ValueError("Action outside environment allowlist")
        else:
            raise ValueError("Unknown action type")

    def parse_decision(self, raw, obs=None):
        if not isinstance(raw, dict):
            raise ValueError("Invalid decision")
        if "action" not in raw:
            return Decision.parse(raw, self.keys)
        # Normalize only the observed unambiguous v3 envelope variants.
        # Never change an action, accept arbitrary extra fields, or infer a v4 anchor.
        if set(raw) - {"action", "hypothesis", "skill"}:
            if (set(raw) - {"action", "hypothesis", "skill", "schema_version", "all"} or
                    type(raw.get("schema_version")) is not int or raw["schema_version"] != 3 or
                    "all" not in raw or raw["action"] is None):
                raise ValueError("Invalid extended decision fields (nest schema_version 3 or 4 under skill)")
            flat = dict(schema_version=3, all=raw["all"], action=raw["action"])
            # Compare validated canonical skill representations; do not silently
            # choose between differing top-level and nested proposals.
            if "skill" in raw:
                if raw["skill"] is None:
                    raise ValueError("Conflicting flattened and nested skills")
                # Validate both before comparison; numeric equality can hide
                # invalid predicate values or schema versions.
                if ExtendedSkill.parse(raw["skill"]) != ExtendedSkill.parse(flat):
                    raise ValueError("Conflicting flattened and nested skills")
            raw = {k:v for k,v in raw.items() if k not in ("schema_version", "all")}
            raw["skill"] = flat
        hypothesis = raw.get("hypothesis", "")
        if not isinstance(hypothesis, str) or len(hypothesis) > 1000:
            raise ValueError("Invalid hypothesis")
        action = ExtendedAction.parse(raw["action"]) if raw["action"] is not None else None
        if action is not None:
            self.authorize(action)
        skill = None
        if raw.get("skill") is not None:
            from .relative import RelativeSkill
            candidate = raw["skill"]
            version = candidate.get("schema_version") if isinstance(candidate,dict) else None
            if (type(version) is int and version == 2 and action is not None and
                    set(candidate) == {"schema_version", "all", "key"} and candidate["key"] is None):
                # The model supplied predicates and an explicit extended action;
                # a null legacy key carries no contradictory action information.
                candidate = dict(schema_version=3, all=candidate["all"], action=raw["action"])
                version = 3
            if type(version) is int and version == 4:
                skill = RelativeSkill.parse(candidate)
                if obs is None or action is None or skill.resolve(obs) != action:
                    raise ValueError("Relative skill must resolve to proposed action")
            elif type(version) is int and version == 3:
                skill = ExtendedSkill.parse(candidate)
            else:
                label = str(version) if type(version) is int and 0 <= version <= 9999 else "missing or invalid"
                raise ValueError(f"Invalid extended skill fields: schema_version {label}; expected 3 or 4")
        if skill is not None and not isinstance(skill, RelativeSkill) and skill.action != action:
            raise ValueError("Skill must use proposed action")
        return Decision(action, hypothesis, skill)


def action_authorized(caps, action):
    try:
        caps.authorize(action)
        return True
    except ValueError:
        return False


def capabilities_for(env):
    caps = getattr(env, "action_capabilities", None)
    if caps is None:
        return ActionCapabilities(tuple(env.allowed_keys))
    if not isinstance(caps, ActionCapabilities) or caps.keys != tuple(env.allowed_keys):
        raise ValueError("Invalid environment capabilities")
    return caps


def action_dict(action):
    return {"kind": "tap", "key": action.key} if isinstance(action, Action) else action.to_dict()
