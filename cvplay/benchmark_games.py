"""Independent, deterministic resettable benchmark adapters.

Only the Environment protocol is consumed by learners. Simulator state and
oracle mechanics are private to the adapters, not policy features.
"""
import random
from PIL import Image, ImageDraw

from .core import Observation, Outcome
from .actions import ActionCapabilities

SPLIT_SEEDS = {
    "train": tuple(range(100, 108)),
    "development": tuple(range(100_000_100, 100_000_108)),
    "holdout": tuple(range(200_000_100, 200_000_108)),
}


def _variant(seed):
    if type(seed) is not int or not 0 <= seed <= 10**9:
        raise ValueError("Invalid benchmark seed")
    return seed // 100_000_000


class TimingPlatformer:
    """Discrete-time jumping task; timing advances on actions, not wall time."""
    allowed_keys = ("a", "s", "d")
    action_capabilities = ActionCapabilities(allowed_keys)

    def __init__(self):
        self.reset(0)

    def reset(self, seed):
        rng = random.Random(seed)
        variant = _variant(seed)
        self.position = 0
        self.air = 0
        self.steps = 0
        self.finished = False
        self.goal = 11 + rng.randrange(4) + min(variant, 2)
        self.gaps = {rng.randrange(2, 4), rng.randrange(5, 7)}
        if variant >= 2:
            self.gaps.add(rng.randrange(8, 10))
        self.controls = dict(zip(self.allowed_keys, rng.sample(["forward", "jump", "wait"], 3)))
        self.sky = (rng.randrange(30, 75), rng.randrange(65, 110), rng.randrange(130, 180))

    def observe(self):
        image = Image.new("RGB", (480, 160), self.sky)
        d = ImageDraw.Draw(image)
        width = 28
        for i in range(self.goal + 1):
            x = 10 + width * i
            if i not in self.gaps:
                d.rectangle((x, 118, x + width - 1, 150), fill=(115, 95, 55))
        x = 10 + width * self.goal
        d.rectangle((x + 14, 56, x + 17, 117), fill="white")
        d.rectangle((x + 17, 56, x + 26, 72), fill=(20, 200, 80))
        x = 10 + width * self.position
        y = 93 - 22 * self.air
        d.rectangle((x + 7, y, x + 21, y + 22), fill=(245, 180, 45))
        return Observation.from_image(image)

    def act(self, action):
        self.action_capabilities.authorize(action)
        if self.finished:
            raise RuntimeError("Episode already terminal")
        self.steps += 1
        move = self.controls[action.key]
        if move == "jump" and self.air == 0:
            self.air = 2
            self.position += 1
        elif move == "forward":
            self.position += 1
        if self.position in self.gaps and self.air == 0:
            self.finished = True
            return Outcome(-1, True)
        if self.position >= self.goal:
            self.finished = True
            return Outcome(1, True)
        self.air = max(0, self.air - 1)
        if self.steps >= 40:
            self.finished = True
            return Outcome(-1, True)
        return Outcome(0, False)

    def close(self):
        pass


class ResourceWorkshop:
    """Turn-based production under a deadline with seeded control mappings."""
    allowed_keys = ("a", "s", "d", "f")
    action_capabilities = ActionCapabilities(allowed_keys)

    def __init__(self):
        self.reset(0)

    def reset(self, seed):
        rng = random.Random(seed)
        variant = _variant(seed)
        self.target = 2 + min(variant, 2)
        self.cost = 2 + rng.randrange(2)
        self.ore = rng.randrange(2)
        self.fuel = rng.randrange(2)
        self.products = 0
        self.steps = 0
        self.limit = 8 + self.target * (self.cost + 2)
        self.finished = False
        self.controls = dict(zip(self.allowed_keys, rng.sample(["ore", "fuel", "build", "wait"], 4)))
        self.background = tuple(rng.randrange(25, 55) for _ in range(3))

    def observe(self):
        image = Image.new("RGB", (320, 220), self.background)
        d = ImageDraw.Draw(image)
        for y, label, value, color in ((12, "ORE", self.ore, (190, 160, 100)),
                                       (60, "FUEL", self.fuel, (210, 80, 65)),
                                       (108, "PRODUCT", self.products, (80, 210, 120))):
            d.text((8, y), label, fill="white")
            d.text((8, y+15), str(value), fill="white")
            for index in range(min(value, 16)):
                x = 65 + index * 15
                d.rectangle((x, y, x+12, y+22), fill=color)
        d.text((8, 158), f"Goal: {self.target} products", fill="white")
        d.text((8, 174), f"Recipe: {self.cost} ore + 1 fuel", fill="white")
        d.text((8, 190), f"Turns remaining: {self.limit-self.steps}", fill="white")
        return Observation.from_image(image)

    def act(self, action):
        self.action_capabilities.authorize(action)
        if self.finished:
            raise RuntimeError("Episode already terminal")
        self.steps += 1
        move = self.controls[action.key]
        if move == "ore":
            self.ore = min(16, self.ore + 1)
        elif move == "fuel":
            self.fuel = min(16, self.fuel + 1)
        elif move == "build" and self.ore >= self.cost and self.fuel:
            self.ore -= self.cost
            self.fuel -= 1
            self.products += 1
        if self.products == self.target:
            self.finished = True
            return Outcome(1, True)
        if self.steps >= self.limit:
            self.finished = True
            return Outcome(-1, True)
        return Outcome(0, False)

    def close(self):
        pass
