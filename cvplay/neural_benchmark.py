"""Independent delayed-reward visual chain, with reserved layout variants."""
import random
from PIL import Image, ImageDraw
from .actions import ActionCapabilities
from .core import Observation, Outcome
from .benchmark_games import SPLIT_SEEDS


class NeuralChain:
    allowed_keys = ("a","s")
    action_capabilities = ActionCapabilities(allowed_keys)

    def reset(self,seed):
        if type(seed) is not int:
            raise ValueError("Invalid chain seed")
        split = next((name for name,seeds in SPLIT_SEEDS.items() if seed in seeds),None)
        if split is None:
            raise ValueError("Chain requires a reserved seed")
        self.rng = random.Random(seed)
        self.stage = 0
        self.done = False
        self.first = self.rng.randrange(2)
        self.split = split
        self.offset = self.rng.randrange(0,12)

    def observe(self):
        color = ((224,40,40),(40,80,224))[(self.first+self.stage)%2]
        # A stable color cue appears across the scene, with an independently
        # relocated bright region and split-specific layout at evaluation.
        image = Image.new("RGB",(96,72),tuple(v//2 for v in color))
        draw = ImageDraw.Draw(image)
        x = {"train":4,"development":24,"holdout":48}[self.split] + self.offset
        draw.rectangle((x,8,x+35,63),fill=color)
        draw.rectangle((3,3,7,6),fill=(160,160,160) if not self.stage else (224,224,224))
        return Observation.from_image(image)

    def act(self,action):
        self.action_capabilities.authorize(action)
        if self.done:
            raise RuntimeError("Episode already terminal")
        if action.key != self.allowed_keys[(self.first+self.stage)%2]:
            self.done = True
            return Outcome(-1,True)
        self.stage += 1
        self.done = self.stage==2
        return Outcome(1 if self.done else 0,self.done)

    def close(self):
        pass
