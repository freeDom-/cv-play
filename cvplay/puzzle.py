"""Second reference environment: a four-gate puzzle with an off-center cue."""
from PIL import Image, ImageDraw

from .core import Observation, Outcome


class GatePuzzle:
    allowed_keys = ("up", "down", "left", "right")
    colors = ((220, 40, 40), (40, 180, 60), (40, 80, 220), (220, 180, 40))
    _controls = ("right", "up", "left", "down")

    def __init__(self):
        self.reset(0)

    def reset(self, seed):
        self.stage = seed % 4
        self.completed = 0

    def observe(self):
        image = Image.new("RGB", (320, 240), (30, 30, 30))
        draw = ImageDraw.Draw(image)
        draw.rectangle((50, 40, 110, 80), fill=self.colors[self.stage])
        draw.text((160, 12), f"Gates: {self.completed}/4", fill="white")
        return Observation.from_image(image)

    def act(self, action):
        if action.key not in self.allowed_keys:
            raise ValueError("Unauthorized key")
        if action.key != self._controls[self.stage]:
            return Outcome(-1, False)
        self.completed += 1
        self.stage = (self.stage + 1) % 4
        return Outcome(1, self.completed == 4)

    def close(self):
        pass
