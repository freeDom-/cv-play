"""Independent transfer challenge with larger irrelevant visual objects.

The source-game color and click mechanic recur in new layouts. No private
object locations are supplied to either candidate or scratch policy.
"""
import random
from PIL import Image,ImageDraw
from .actions import ActionCapabilities
from .benchmark_games import SPLIT_SEEDS
from .core import Observation,Outcome


class TransferChallenge:
    allowed_keys=()
    action_capabilities=ActionCapabilities((),("click",),("left",))

    def reset(self,seed):
        if type(seed) is not int:
            raise ValueError("Invalid transfer seed")
        split=next((k for k,v in SPLIT_SEEDS.items() if seed in v),None)
        if split is None:
            raise ValueError("Transfer requires a reserved seed")
        rng=random.Random(seed)
        self.stage=0
        x={"train":10,"development":112,"holdout":220}[split]+rng.randrange(0,40)
        y=rng.randrange(12,48)
        self.target=(x,y,x+32,y+32)
        a,b=rng.randrange(10,240),rng.randrange(10,240)
        self.distractors=((a,90,a+59,149),(b,165,b+49,214))

    def observe(self):
        image=Image.new("RGB",(320,240),(24,48,80))
        draw=ImageDraw.Draw(image)
        if self.stage==0:
            draw.rectangle(self.target,fill=(240,216,32))
            draw.rectangle(self.distractors[0],fill=(224,64,64))
            draw.rectangle(self.distractors[1],fill=(64,160,224))
        elif self.stage==1:
            draw.rectangle(self.distractors[1],fill=(64,160,224))
        return Observation.from_image(image)

    def act(self,action):
        self.action_capabilities.authorize(action)
        if self.stage>=2:
            raise RuntimeError("Transfer challenge already terminal")
        x,y=action.point
        left,top,right,bottom=self.target if self.stage==0 else self.distractors[1]
        success=left<=x*319<=right and top<=y*239<=bottom
        if success:
            self.stage+=1
        return Outcome(1 if success else -1,self.stage==2)

    def close(self):
        pass
