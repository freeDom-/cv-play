"""Small in-process visual game for the offline mixed-learning qualification."""
from PIL import Image, ImageDraw

from .actions import ActionCapabilities
from .core import Observation, Outcome


GAME = "relocated-mixed-menu"
UNKNOWN_SEED = 729999900
WIDTH, HEIGHT = 320, 240


class RelocatedMenuPuzzle:
    allowed_keys = ("enter", "escape")
    action_capabilities = ActionCapabilities(allowed_keys, ("click",), ("left",))

    def __init__(self):
        self.reset(320000000)

    def reset(self, seed):
        if type(seed) is not int or not (320000000 <= seed < 340000000
                                         or 720000000 <= seed < 740000000):
            raise ValueError("Invalid relocated menu split seed")
        self._stage = "unknown" if seed == UNKNOWN_SEED else "menu"
        self._unlocked = False
        shift = (5 + seed % 9) * 3
        if seed < 340000000:
            self._widget = (22 + shift, 75, 66 + shift, 119)
            self._target = (216 - shift, 122, 260 - shift, 166)
        else:
            # Training never sees the widget or game target on these sides.
            self._widget = (212 + shift, 103, 256 + shift, 147)
            self._target = (31 + shift, 137, 75 + shift, 181)

    def observe(self):
        palette = {"menu": (18, 34, 52), "modal": (65, 20, 20),
                   "game": (20, 66, 33), "goal": (190, 242, 80),
                   "unknown": (160, 21, 153)}
        image = Image.new("RGB", (WIDTH, HEIGHT), palette[self._stage])
        draw = ImageDraw.Draw(image)
        if self._stage == "menu":
            draw.rectangle(self._widget, fill=(245, 214, 44))
            draw.rectangle((126, 172, 176, 208), fill=(43, 109, 245))
        elif self._stage == "modal":
            draw.rectangle((60, 65, 112, 114), fill=(236, 80, 40))
        elif self._stage == "game":
            draw.rectangle(self._target, fill=(45, 222, 230))
            draw.rectangle((136, 76, 176, 116), fill=(235, 65, 40))
        elif self._stage == "unknown":
            draw.rectangle((90, 125, 132, 165), fill=(100, 141, 245))
        elif self._stage == "goal":
            draw.rectangle((135, 98, 184, 147), fill=(247, 247, 247))
        return Observation.from_image(image)

    def act(self, action):
        self.action_capabilities.authorize(action)

        def clicked(bounds):
            if getattr(action, "kind", None) != "click":
                return False
            x, y = action.point
            left, top, right, bottom = bounds
            return left <= x * (WIDTH - 1) <= right and top <= y * (HEIGHT - 1) <= bottom

        before = self._stage
        if before == "menu":
            if not self._unlocked and clicked(self._widget):
                self._stage = "modal"
            elif self._unlocked and action.key == "enter":
                self._stage = "game"
        elif before == "modal" and action.key == "escape":
            # Byte-identical menu before and after Back; only action context
            # distinguishes opening the widget from entering the game.
            self._stage = "menu"
            self._unlocked = True
        elif before == "game" and clicked(self._target):
            self._stage = "goal"
        return Outcome(1 if before != self._stage else -1, self._stage == "goal")

    def close(self):
        pass
