"""Independent two-player visual take-away game. Native rules stay here."""
import random
from PIL import Image,ImageDraw
from .actions import ActionCapabilities
from .benchmark_games import SPLIT_SEEDS
from .core import Observation

GAME="selfplay-takeaway"
MAX_PLIES=9


class TakeawayDuel:
    allowed_keys=("a","s")
    action_capabilities=ActionCapabilities(allowed_keys)

    def reset(self,seed):
        if type(seed) is not int or not any(seed in seeds for seeds in SPLIT_SEEDS.values()):
            raise ValueError("Duel requires a reserved seed")
        self.tokens=random.Random(seed).randrange(3,10)
        self.turn=0
        self.winner=None

    def observe(self,role):
        if type(role) is not int or role not in (0,1):
            raise ValueError("Invalid duel role")
        image=Image.new("RGB",(96,72),(30,40,52))
        draw=ImageDraw.Draw(image)
        for i in range(self.tokens):
            x=7+(i%5)*17
            y=18+(i//5)*23
            draw.ellipse((x,y,x+12,y+12),fill=(240,200,40))
        draw.rectangle((3,3,14,9),fill=(180,64,96) if role==0 else (40,180,160))
        return Observation.from_image(image)

    def act(self,role,action):
        self.action_capabilities.authorize(action)
        if self.winner is not None or type(role) is not int or role!=self.turn:
            raise RuntimeError("Duel turn or terminal state differs")
        take=self.allowed_keys.index(action.key)+1
        if take>self.tokens:
            self.winner=1-role  # A legal input may be an illegal game move.
        else:
            self.tokens-=take
            if self.tokens==0:
                self.winner=role
            else:
                self.turn=1-role
        return self.winner

    def close(self):
        pass
