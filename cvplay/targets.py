"""Synthetic reference puzzle requiring click, hold and drag actions."""
from PIL import Image, ImageDraw

from .actions import ActionCapabilities, ExtendedAction
from .core import Observation, Outcome


class TargetPuzzle:
    allowed_keys = ("space",)
    action_capabilities = ActionCapabilities(allowed_keys, ("hold", "click", "drag"), ("left",))
    colors = ((220, 40, 40), (40, 180, 60), (40, 80, 220))

    def __init__(self):
        self.reset(0)

    def reset(self, seed):
        self.stage = seed % 3
        self.completed = 0

    def observe(self):
        image = Image.new("RGB", (320, 240), self.colors[self.stage])
        draw = ImageDraw.Draw(image)
        draw.text((10, 10), f"Targets: {self.completed}/3", fill="white")
        return Observation.from_image(image)

    def act(self, action):
        self.action_capabilities.authorize(action)
        good = isinstance(action, ExtendedAction) and (
            (self.stage == 0 and action.kind == "click" and action.point[0] < .4 and action.point[1] < .4)
            or (self.stage == 1 and action.kind == "hold" and action.keys == ("space",) and action.duration_ms >= 200)
            or (self.stage == 2 and action.kind == "drag" and action.point[0] < .4 and action.end[0] > .6))
        if not good:
            return Outcome(-1, False)
        self.completed += 1
        self.stage = (self.stage + 1) % 3
        return Outcome(1, self.completed == 3)

    def close(self):
        pass
