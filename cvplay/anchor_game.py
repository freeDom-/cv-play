"""Small independent reference fixture: locate one target, irrespective of position."""
import random

from PIL import Image, ImageDraw

from .actions import ActionCapabilities, ExtendedAction
from .core import Observation, Outcome


class AnchorPuzzle:
    allowed_keys = ()
    action_capabilities = ActionCapabilities((), ("click",), ("left",))

    def __init__(self):
        self.reset(0)

    def reset(self, seed):
        rng = random.Random(seed)
        self.x, self.y = rng.randrange(20, 267), rng.randrange(20, 187)
        self.done = False

    def observe(self):
        image = Image.new("RGB", (320, 240), (24, 48, 80))
        if not self.done:
            ImageDraw.Draw(image).rectangle((self.x, self.y, self.x+32, self.y+32), fill=(240, 216, 32))
        return Observation.from_image(image)

    def act(self, action):
        self.action_capabilities.authorize(action)
        x, y = action.point
        success = (not self.done and isinstance(action, ExtendedAction) and
                   self.x <= x*319 <= self.x+32 and self.y <= y*239 <= self.y+32)
        self.done = bool(success)
        return Outcome(1 if success else -1, bool(success))

    def close(self):
        pass
