"""Independent offline reasoning fixture; private rules are not policy inputs."""
import random
from PIL import Image,ImageDraw
from .actions import ActionCapabilities
from .benchmark_games import SPLIT_SEEDS
from .core import Observation,Outcome

GAME="reasoning-relay"
MAX_STEPS=2
CAPS=ActionCapabilities(("a","s"))


class ReasoningRelay:
    allowed_keys=CAPS.keys
    action_capabilities=CAPS

    def reset(self,seed):
        if type(seed) is not int:
            raise ValueError("Invalid reasoning seed")
        split=next((k for k,v in SPLIT_SEEDS.items() if seed in v),None)
        if split is None:
            raise ValueError("Reasoning fixture requires a reserved seed")
        self.rng=random.Random(seed)
        self.stage=0
        self.done=False
        self.success=False
        self.steps=0
        self.x={"train":18,"development":112,"holdout":206}[split]+self.rng.randrange(0,20)
        self.y=45+self.rng.randrange(0,35)
        self.distractor_x=self.rng.randrange(10,260)

    def observe(self):
        image=Image.new("RGB",(320,240),(16,24,32))
        draw=ImageDraw.Draw(image)
        # Unique appearance cues, varied positions and an irrelevant distractor.
        color=((224,64,32),(224,192,32))[self.stage] if not self.done else ((32,224,64) if self.success else (64,96,224))
        draw.rectangle((self.x,self.y,self.x+49,self.y+49),fill=color)
        draw.rectangle((self.distractor_x,172,self.distractor_x+29,201),fill=(160,64,160))
        return Observation.from_image(image)

    def act(self,action):
        CAPS.authorize(action)
        if self.done:
            raise RuntimeError("Episode already terminal")
        self.steps+=1
        if action.key!=("a","s")[self.stage]:
            self.done=True
            return Outcome(-1,True)
        if self.stage==1:
            self.done=self.success=True
            return Outcome(1,True)
        self.stage=1
        return Outcome(0,False)

    def close(self):
        pass
