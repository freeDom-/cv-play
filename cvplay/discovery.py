"""Bounded visual proposal search for resettable reference environments."""
from collections import deque
from itertools import combinations, islice, product
from io import BytesIO

from PIL import Image

from .actions import ActionCapabilities, ExtendedAction, action_authorized
from .core import Action, Decision, ExtendedSkill, Skill
from .demo import PROBES

MAX_STATES = 128
MAX_PROPOSALS = 256
MAX_REGIONS = 6
# Broad durations first, then intermediate values; no unbounded input-down state.
DURATIONS = (250, 500, 750, 125, 375, 625, 875, 1000, 25)


def visual_points(obs):
    """Find representative points of small, connected, quantized color regions.

    Work on at most 32 x 24 cells. This is a heuristic, not object recognition.
    Choose an actual region cell nearest its centroid, not a possibly empty
    bounding-box center. Large background and single-cell noise are excluded.
    """
    with Image.open(BytesIO(obs.png)) as image:
        image = image.convert("RGB")
        image.thumbnail((32, 24), Image.Resampling.NEAREST)
        w, h = image.size
        colors = [tuple(v // 32 for v in image.getpixel((x, y)))
                  for y in range(h) for x in range(w)]
    visited = set()
    regions = []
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
            regions.append((len(region), ((x+.5)/w, (y+.5)/h)))
    regions.sort(key=lambda r: (-r[0], r[1]))
    return tuple(point for _, point in regions[:MAX_REGIONS])


def _points(regions):
    # Visual proposals first; progressively finer uniform cell centers as fallback.
    yield from regions
    for size in (2, 4, 8):
        yield from product(((i+.5)/size for i in range(size)), repeat=2)


def _round_robin(streams):
    active = deque(iter(stream) for stream in streams)
    while active:
        stream = active.popleft()
        try:
            yield next(stream)
        except StopIteration:
            continue
        active.append(stream)


def _directed_pairs(points):
    # Cover different start positions before increasing the index separation.
    return tuple((p, points[(i+offset) % len(points)])
                 for offset in range(1, len(points))
                 for i, p in enumerate(points))


def _drag_samples(pairs, buttons):
    # Give a small set of distinct paths a baseline trial before varying
    # duration and button. Then diagonally enumerate the remaining samples.
    if not pairs or not buttons:
        return
    initial = min(3, len(pairs))
    for p, q in pairs[:initial]:
        yield p, q, DURATIONS[0], buttons[0]
    for rank in range(len(pairs) + len(DURATIONS) + len(buttons) - 2):
        for i in range(min(rank+1, len(pairs))):
            for d in range(min(rank-i+1, len(DURATIONS))):
                b = rank-i-d
                if b < len(buttons) and not (i < initial and d == b == 0):
                    p, q = pairs[i]
                    yield p, q, DURATIONS[d], buttons[b]


def proposals(obs, caps, *, regions=None):
    """Interleave action families; failures unlock later spatial/time samples.

    Caps and action schemas are checked before a proposal is exposed. Enumeration
    is lazy, deterministic and bounded; no game-specific coordinates are supplied.
    """
    regions = visual_points(obs) if regions is None else regions
    points = tuple(dict.fromkeys(_points(regions)))

    def make(kind, **fields):
        return ExtendedAction.parse(dict(kind=kind, **fields))

    streams = [(Action(key) for key in caps.keys)]
    if "hold" in caps.extended:
        streams.append(make("hold", keys=[key], duration_ms=d)
                       for d in DURATIONS for key in caps.keys)
    if "chord" in caps.extended:
        key_sets = tuple(islice(combinations(caps.keys, 2), 16)) + tuple(islice(combinations(caps.keys, 3), 8))
        streams.append(make("chord", keys=keys, duration_ms=d)
                       for d in DURATIONS for keys in key_sets)
    if "click" in caps.extended:
        streams.append(make("click", point=p, button=b) for p in points for b in caps.buttons)
    if "move" in caps.extended:
        streams.append(make("move", point=p) for p in points)
    if "scroll" in caps.extended:
        streams.append(make("scroll", point=p, ticks=t)
                       for p in points for t in (1, -1, 2, -2, 3, -3))
    if "drag" in caps.extended:
        visual_pairs = _directed_pairs(regions)
        coarse = tuple(dict.fromkeys(regions + tuple(islice(_points(()), 20))))
        visual_set = set(visual_pairs)
        fallback_pairs = tuple(pair for pair in _directed_pairs(coarse) if pair not in visual_set)
        samples = _round_robin((_drag_samples(visual_pairs, caps.buttons),
                               _drag_samples(fallback_pairs, caps.buttons)))
        streams.append(make("drag", point=p, end=q, button=b, duration_ms=d)
                       for p, q, d, b in samples)
    seen = set()
    for action in _round_robin(streams):
        if action in seen or not action_authorized(caps, action):
            continue
        seen.add(action)
        yield action
        if len(seen) >= MAX_PROPOSALS:
            return


class AdaptiveActionModel:
    """Reference exploration with bounded state-local direct-feedback memory.

    Probe colors and detected region layouts identify trial states; visual
    regions determine pointer candidates. Neither region tracking nor learned relative coordinates are
    part of the current declarative skill schema.
    """
    def __init__(self):
        self.attempts = {}
        self._last_frame = None
        self._last_signature = None

    def _signature(self, obs):
        digest = obs.digest
        if digest != self._last_frame:
            regions = visual_points(obs)
            pixels = obs.pixels(PROBES + regions)
            self._last_signature = (pixels[:len(PROBES)], tuple(zip(regions, pixels[len(PROBES):])))
            self._last_frame = digest
        return self._last_signature

    def decide(self, obs, allowed_keys, history, goal):
        return self.decide_action(obs, ActionCapabilities(tuple(allowed_keys)), history, goal)

    def decide_action(self, obs, capabilities, history, goal):
        signature = self._signature(obs)
        if signature not in self.attempts and len(self.attempts) >= MAX_STATES:
            return Decision(None, "Visual state budget exhausted")
        outcomes = self.attempts.setdefault(signature, {})
        positive = next((a for a, r in outcomes.items()
                         if r is not None and r > 0 and action_authorized(capabilities, a)), None)
        if positive is not None:
            skill = self._skill(signature, positive)
            return Decision(positive, "Replay action with positive native evidence", skill)
        if len(outcomes) >= MAX_PROPOSALS:
            return Decision(None, "Action budget exhausted")
        for action in proposals(obs, capabilities, regions=tuple(p for p, _ in signature[1])):
            if action not in outcomes:
                return Decision(action, "Test next bounded visual or temporal proposal")
        return Decision(None, "No untested authorized proposal")

    def _skill(self, signature, action):
        if len(self.attempts) < 2:
            return None
        probes, _ = signature
        # Current skills use fixed probe coordinates. If observed layouts
        # alias those probes, abstain instead of emitting an ambiguous rule.
        others = [other[0] for other in self.attempts if other != signature]
        if probes in others:
            return None
        cls = Skill if isinstance(action, Action) else ExtendedSkill
        for i, (x, y) in enumerate(PROBES):
            if all(other[i] != probes[i] for other in others):
                return cls(x, y, probes[i], 0, action)
        parts = tuple(cls(x, y, rgb, 0, action) for (x, y), rgb in zip(PROBES, probes))
        first = parts[0]
        return cls(first.x, first.y, first.rgb, first.tolerance, action, parts[1:])

    def observe_outcome(self, obs, action, outcome, reward_source):
        signature = self._signature(obs)
        outcomes = self.attempts.get(signature)
        if outcomes is not None and (action in outcomes or len(outcomes) < MAX_PROPOSALS):
            # Unknown/proxy outcomes exhaust a trial but never qualify a skill.
            outcomes[action] = outcome.reward if reward_source == "native" else None

    observe_action_outcome = observe_outcome
