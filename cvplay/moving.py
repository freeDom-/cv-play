"""Seeded multi-stage reference fixture with relocated objects and distractors."""
import random

from PIL import Image, ImageDraw

from .actions import ActionCapabilities
from .core import Observation, Outcome


class MovingPuzzle:
    allowed_keys = ()
    action_capabilities = ActionCapabilities((), ("click", "drag"), ("left",))
    colors = {"click": (240, 216, 32), "start": (32, 216, 240),
              "end": (32, 224, 64), "distractor": (224, 64, 64)}

    def __init__(self):
        self.reset(0)

    def reset(self, seed):
        self.rng = random.Random(seed)
        self.stage = 0
        self._layout()

    def _layout(self):
        names = ("click", "distractor") if self.stage == 0 else ("start", "end", "distractor")
        slots = self.rng.sample(range(12), len(names))
        self.objects = {}
        for name, slot in zip(names, slots):
            x = 8 + (slot % 4)*76 + self.rng.randrange(12)
            y = 8 + (slot // 4)*76 + self.rng.randrange(12)
            self.objects[name] = (x, y, x+32, y+32)

    def observe(self):
        image = Image.new("RGB", (320, 240), (24, 48, 80))
        draw = ImageDraw.Draw(image)
        if self.stage < 2:
            for name, bounds in self.objects.items():
                draw.rectangle(bounds, fill=self.colors[name])
        return Observation.from_image(image)

    def act(self, action):
        self.action_capabilities.authorize(action)
        def inside(point, name):
            x, y = point
            l, t, r, b = self.objects[name]
            return l <= x*319 <= r and t <= y*239 <= b
        success = (self.stage == 0 and action.kind == "click" and inside(action.point, "click")
                   or self.stage == 1 and action.kind == "drag" and inside(action.point, "start")
                   and inside(action.end, "end"))
        if success:
            self.stage += 1
        if self.stage < 2:
            # Even a failed action can change the layout; repeated decisions
            # without a state change still see the same screenshot.
            self._layout()
        return Outcome(1 if success else -1, self.stage == 2)

    def close(self):
        pass
