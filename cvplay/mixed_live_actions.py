"""Versioned offline mixed-action hypotheses. No dispatch or persistence."""
import json

from .actions import ActionCapabilities, ExtendedAction, action_dict
from .core import Action
from .live_learning import candidate_diagnostics
from .relative import RelativeSkill
from .storage import canonical

# Generic fixed duration grid from the existing discovery policy.
from .discovery import DURATIONS

MAX_KEYBOARD_CANDIDATES=512


def keyboard_rule(action):
    if not isinstance(action, Action) and not (
            isinstance(action, ExtendedAction) and action.kind=="hold"):
        raise ValueError("Expected bounded keyboard action")
    return canonical(dict(schema_version=1, keyboard=action_dict(action)))


def validate_mixed_rule(value,caps):
    """Validate a canonical relative or single-key hypothesis against scope."""
    if type(value) is not str or len(value)>4096:
        raise ValueError("Invalid mixed action rule")
    raw=json.loads(value)
    if type(raw) is dict and "keyboard" in raw:
        if set(raw)!={"schema_version","keyboard"} or type(raw["schema_version"]) is not int or raw["schema_version"]!=1:
            raise ValueError("Invalid keyboard hypothesis")
        data=raw["keyboard"]
        if type(data) is not dict:
            raise ValueError("Invalid keyboard hypothesis")
        if data.get("kind")=="tap" and set(data)=={"kind","key"}:
            action=Action(data["key"])
        elif data.get("kind")=="hold":
            action=ExtendedAction.parse(data)
            if action.duration_ms not in DURATIONS:
                raise ValueError("Hold outside mixed duration grid")
        else:
            raise ValueError("Unsupported mixed keyboard action")
        caps.authorize(action)
        if keyboard_rule(action)!=value:
            raise ValueError("Noncanonical mixed keyboard rule")
        return action
    skill=RelativeSkill.parse(raw)
    caps.authorize(skill.action)
    if canonical(skill.to_dict())!=value:
        raise ValueError("Noncanonical relative rule")
    return skill


def mixed_candidates(obs,caps):
    """Enumerate existing safe relative pointers and scoped taps/holds.

    Pointer ambiguity never authorizes a coordinate guess. Keyboard candidates
    do not need a visible anchor, including when a screen has no small region.
    """
    if type(caps) is not ActionCapabilities:
        raise ValueError("Invalid mixed action scope")
    _,pointer,diagnostic=candidate_diagnostics(obs,caps)
    count=len(caps.keys)*(1+len(DURATIONS)*("hold" in caps.extended))
    if count>MAX_KEYBOARD_CANDIDATES:
        raise ValueError("Mixed keyboard candidate budget exceeded")
    keyboard=[Action(key) for key in caps.keys]
    if "hold" in caps.extended:
        keyboard.extend(ExtendedAction("hold",keys=(key,),duration_ms=ms)
                        for ms in DURATIONS for key in caps.keys)
    for action in keyboard:
        caps.authorize(action)
    # Keep pointer ordering unchanged, and interleave key families on a stable grid.
    pool=pointer+tuple((keyboard_rule(action),action) for action in keyboard)
    report=dict(pointer=diagnostic,keyboard_candidates=len(keyboard),
                candidate_count=len(pool),unsupported_action_kinds=sorted(set(caps.extended)-{"click","drag","hold"}))
    return pool,report
