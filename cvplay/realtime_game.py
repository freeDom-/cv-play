"""Independent clock-driven hurdle fixture; no policy reads its private state."""
from dataclasses import replace
import random
import time

from PIL import Image, ImageDraw

from .actions import ActionCapabilities
from .core import Observation, Outcome


class RealtimeHurdles:
    """Three approaching hurdles; elapsed time, not observations, moves them."""
    allowed_keys = ("a","s","d")
    action_capabilities = ActionCapabilities(allowed_keys)

    def __init__(self, *, clock=time.monotonic):
        self._clock = clock
        self.reset(0)

    def reset(self,seed):
        if type(seed) is not int or not 0 <= seed <= 10**9:
            raise ValueError("Invalid hurdle seed")
        rng = random.Random(seed)
        self._period = .12+rng.randrange(3)*.02
        self._jump_key = ("a","s","d")[seed%3]
        self._stage = 0
        self._start = self._clock()
        self._terminal = False

    def _position(self,now):
        tick = max(0,int((now-self._start)/self._period))
        return 140-20*(tick%6)

    def observe(self):
        captured_at = self._clock()
        x = self._position(captured_at)
        image = Image.new("RGB",(240,160),(20,40,60))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0,120,239,159),fill=(80,100,60))
        draw.rectangle((28,92,42,119),fill=(240,210,50))
        if not self._terminal:
            draw.rectangle((x,96,x+19,119),fill=(220,40,40))
        for index in range(3):
            draw.rectangle((10+index*18,10,22+index*18,22),
                           fill=(60,220,80) if index<self._stage else (80,80,80))
        # Display the control cue as a visible label, not a policy input.
        draw.text((170,12),self._jump_key.upper(),fill="white")
        return replace(Observation.from_image(image),captured_at=captured_at)

    def act(self,action):
        self.action_capabilities.authorize(action)
        if self._terminal:
            raise RuntimeError("Hurdle game already terminal")
        now = self._clock()
        if action.key != self._jump_key or self._position(now) != 60:
            return Outcome(-1,False)
        self._stage += 1
        self._start = now
        self._terminal = self._stage == 3
        return Outcome(1,self._terminal)

    def close(self):
        pass
