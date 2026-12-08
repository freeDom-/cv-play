"""Independent extended-action fixture: click a visual target, then time a hold."""
import random
from PIL import Image, ImageDraw

from .actions import ActionCapabilities, ExtendedAction
from .benchmark_games import SPLIT_SEEDS
from .core import Observation, Outcome

GAME = "actor-challenge"
MAX_STEPS = 6


class ActorChallenge:
    allowed_keys = ("a",)
    action_capabilities = ActionCapabilities(allowed_keys,("click","hold"),("left",))

    def reset(self,seed):
        if type(seed) is not int:
            raise ValueError("Invalid actor benchmark seed")
        split=next((name for name,seeds in SPLIT_SEEDS.items() if seed in seeds),None)
        if split is None:
            raise ValueError("Actor benchmark requires a reserved seed")
        rng=random.Random(seed)
        self.stage=0
        self.steps=0
        self.done=False
        self.side=rng.randrange(2)
        self.duration=rng.choice((250,750))
        self.offset={"train":0,"development":3,"holdout":-3}[split]
        self.y=36+rng.randrange(-3,4)+self.offset

    def observe(self):
        image=Image.new("RGB",(96,72),(20,28,40))
        draw=ImageDraw.Draw(image)
        if self.stage==0:
            x=(24,72)[self.side]+self.offset
            draw.rectangle((x-10,self.y-11,x+10,self.y+11),fill=(240,216,32))
        else:
            color=(40,180,90) if self.duration==250 else (170,60,220)
            draw.rectangle((8,8,87,63),fill=color)
            draw.rectangle((12,32,12+(16 if self.duration==250 else 64),42),fill="white")
        draw.rectangle((2,2,7,5),fill=(160,160,160) if not self.stage else (224,224,224))
        return Observation.from_image(image)

    def act(self,action):
        self.action_capabilities.authorize(action)
        if self.done:
            raise RuntimeError("Episode already terminal")
        self.steps+=1
        correct=False
        if isinstance(action,ExtendedAction):
            if self.stage==0 and action.kind=="click":
                x,y=action.point
                correct=abs(x*95-((24,72)[self.side]+self.offset))<=10 and abs(y*71-self.y)<=11
            elif self.stage==1 and action.kind=="hold":
                correct=action.keys==("a",) and abs(action.duration_ms-self.duration)<=100
        if correct:
            self.stage+=1
            if self.stage==2:
                self.done=True
                return Outcome(1,True)
        if self.steps>=MAX_STEPS:
            self.done=True
            return Outcome(-1,True)
        return Outcome(1 if correct else -1,False)

    def close(self):
        pass
