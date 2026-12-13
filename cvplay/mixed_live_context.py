"""Bounded visual and causal context for offline mixed-action hypotheses."""
from collections import Counter
import json

from .actions import ActionCapabilities, action_dict
from .live_learning import MAX_REGIONS
from .relative import regions
from .storage import canonical

GRID=tuple(((x+.5)/8,(y+.5)/6) for y in range(6) for x in range(8))
FAMILIES=("tap","hold","click","drag")
MAX_CONTEXT_BYTES=2048


def _color(value):
    return (type(value) is list and len(value)==3 and
            all(type(x) is int and 0<=x<=7 for x in value))


def validate_context(value):
    if type(value) is not str or len(value)>MAX_CONTEXT_BYTES:
        raise ValueError("Invalid mixed context")
    raw=json.loads(value)
    if (type(raw) is not dict or set(raw)!={"version","background","regions","previous_positive"}
            or type(raw["version"]) is not int or raw["version"]!=1
            or not _color(raw["background"]) or type(raw["regions"]) is not list
            or len(raw["regions"])>MAX_REGIONS or not all(_color(c) for c in raw["regions"])
            or raw["regions"]!=sorted(raw["regions"])
            or raw["previous_positive"] not in (None,*FAMILIES) or canonical(raw)!=value):
        raise ValueError("Invalid mixed context")
    return raw


class CausalContext:
    """Session-local context; advance only after an admitted positive outcome.

    The most recent positive action family is a coarse causal-history feature,
    not a claim that the action caused semantic game progress. Nonpositive
    outcomes do not create new contexts or hide failed-action counts.
    """
    def __init__(self):
        self.previous_positive=None

    def describe(self,obs):
        visible=regions(obs)
        if len(visible)>MAX_REGIONS:
            return None
        samples=Counter(tuple(c//32 for c in pixel) for pixel in obs.pixels(GRID))
        background=min(samples,key=lambda c:(-samples[c],c))
        value=canonical(dict(version=1,background=list(background),
            regions=sorted(list(r.color) for r in visible),
            previous_positive=self.previous_positive))
        validate_context(value)
        return value

    def advance(self,action,reward,caps):
        if type(caps) is not ActionCapabilities:
            raise ValueError("Invalid mixed context scope")
        caps.authorize(action)
        family=action_dict(action)["kind"]
        if family not in FAMILIES:
            raise ValueError("Unsupported mixed context action")
        # Callers validate finite numeric native outcomes before advancing.
        import math
        if type(reward) not in (int,float) or not math.isfinite(reward) or abs(reward)>1e6:
            raise ValueError("Invalid mixed context reward")
        if reward>0:
            self.previous_positive=family
