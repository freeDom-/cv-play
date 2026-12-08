"""Independent synthetic fixture with off-grid targets and a narrow hold window."""
from PIL import Image, ImageDraw

from .actions import ActionCapabilities, ExtendedAction
from .core import Observation, Outcome


class MarkerPuzzle:
    allowed_keys = ("space",)
    action_capabilities = ActionCapabilities(allowed_keys, ("click", "hold", "drag"), ("left",))
    colors = ((48, 64, 96), (64, 96, 48), (96, 48, 64))

    def __init__(self):
        self.reset(0)

    def reset(self, seed):
        self.stage = seed % 3
        self.completed = 0

    def observe(self):
        image = Image.new("RGB", (320, 240), self.colors[self.stage])
        draw = ImageDraw.Draw(image)
        draw.text((10, 10), f"Markers: {self.completed}/3", fill="white")
        if self.stage == 0:
            draw.rectangle((22, 145, 58, 181), fill=(240, 216, 32))
        elif self.stage == 2:
            draw.rectangle((22, 145, 58, 181), fill=(240, 216, 32))
            draw.rectangle((258, 27, 290, 53), fill=(32, 216, 240))
        return Observation.from_image(image)

    def act(self, action):
        self.action_capabilities.authorize(action)
        def inside(point, bounds):
            x, y = point
            left, top, right, bottom = bounds
            return left <= x*319 <= right and top <= y*239 <= bottom
        start = (22, 145, 58, 181)
        end = (258, 27, 290, 53)
        success = isinstance(action, ExtendedAction) and (
            (self.stage == 0 and action.kind == "click" and inside(action.point, start))
            or (self.stage == 1 and action.kind == "hold" and 700 <= action.duration_ms <= 800)
            or (self.stage == 2 and action.kind == "drag" and inside(action.point, start)
                and inside(action.end, end)))
        if not success:
            return Outcome(-1, False)
        self.stage = (self.stage + 1) % 3
        self.completed += 1
        return Outcome(1, self.completed == 3)

    def close(self):
        pass
