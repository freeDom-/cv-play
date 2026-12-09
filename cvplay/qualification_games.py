"""Independent visual fixtures for additional game genres.

Actions advance logical time. These small public tasks are not commercial
games or real-time engines. Learners consume only the Environment protocol.
"""
import random
from PIL import Image,ImageDraw
from .actions import ActionCapabilities
from .core import Observation,Outcome


class Fixture:
    allowed_keys=("a","s","d")
    action_capabilities=ActionCapabilities(allowed_keys)
    limit=18
    moves=()

    def __init__(self):
        self.reset(0)

    def reset(self,seed):
        if type(seed) is not int or not 0<=seed<=10**9:
            raise ValueError("Invalid fixture seed")
        rng=random.Random(seed)
        self.controls=dict(zip(self.allowed_keys,rng.sample(self.moves,len(self.moves))))
        self.background=tuple(rng.randrange(24,64) for _ in range(3))
        self.steps=0
        self.finished=False
        self._reset(rng)

    def act(self,action):
        self.action_capabilities.authorize(action)
        if self.finished:
            raise RuntimeError("Episode already terminal")
        self.steps+=1
        result=self._move(self.controls[action.key])
        if result is None and self.steps>=self.limit:
            result=-1
        self.finished=result is not None
        return Outcome(0 if result is None else result,self.finished)

    def canvas(self):
        image=Image.new("RGB",(240,160),self.background)
        draw=ImageDraw.Draw(image)
        draw.text((8,142),f"Turns: {self.limit-self.steps}",fill="white")
        return image,draw

    def close(self):
        pass


class LaneRace(Fixture):
    """Lane navigation with approaching obstacles and a finish line."""
    moves=("left","right","forward")

    def _reset(self,rng):
        self.lane=1
        self.distance=0
        self.track=[rng.randrange(3) for _ in range(8)]

    def _move(self,move):
        if move=="left":
            self.lane=max(0,self.lane-1)
        elif move=="right":
            self.lane=min(2,self.lane+1)
        else:
            if self.track[self.distance]==self.lane:
                return -1
            self.distance+=1
            if self.distance==len(self.track):
                return 1
        return None

    def observe(self):
        image,d=self.canvas()
        for lane in range(3):
            x=32+lane*60
            d.rectangle((x,15,x+54,125),fill=(90,90,90))
        for index,lane in enumerate(self.track[self.distance:self.distance+4]):
            x=32+lane*60;y=102-index*24
            d.rectangle((x+10,y-12,x+44,y+2),fill=(200,60,55))
        x=32+self.lane*60
        d.rectangle((x+17,112,x+36,125),fill=(60,200,245))
        d.text((8,2),f"Race {self.distance}/{len(self.track)}",fill="white")
        return Observation.from_image(image)


class TurnQuest(Fixture):
    """Turn-based exploration: travel, rest and collect quest items."""
    moves=("travel","rest","collect")

    def _reset(self,rng):
        self.energy=5
        self.position=0
        self.items=0
        self.locations={rng.randrange(1,3),rng.randrange(3,5)}
        self.goal=5

    def _move(self,move):
        if move=="rest":
            self.energy=min(5,self.energy+2)
        elif move=="travel":
            self.energy-=1
            self.position=min(self.goal,self.position+1)
        elif self.position in self.locations:
            self.locations.remove(self.position)
            self.items+=1
        if self.position==self.goal and self.items==2:
            return 1
        if self.energy<0:
            return -1
        return None

    def observe(self):
        image,d=self.canvas()
        d.text((8,8),f"Energy: {self.energy}  Items: {self.items}/2",fill="white")
        for i in range(6):
            x=12+i*37
            d.rectangle((x,75,x+28,107),fill=(80,115,70))
            if i in self.locations:
                d.ellipse((x+7,80,x+21,94),fill=(220,180,60))
        x=12+self.position*37
        d.rectangle((x+9,110,x+19,129),fill=(60,200,245))
        d.text((8,45),"Reach the far end with both items",fill="white")
        return Observation.from_image(image)


class SupplyStrategy(Fixture):
    """Discrete strategy: collect resources, build capacity, deliver supplies."""
    moves=("collect","build","deliver")

    def _reset(self,rng):
        self.resources=rng.randrange(1,3)
        self.capacity=0
        self.deliveries=0
        self.required=rng.randrange(1,3)

    def _move(self,move):
        if move=="collect":
            self.resources=min(8,self.resources+2)
        elif move=="build" and self.resources>=2:
            self.resources-=2
            self.capacity=min(4,self.capacity+1)
        elif move=="deliver" and self.capacity>=self.required and self.resources:
            self.resources-=1
            self.deliveries+=1
            self.required=1+self.deliveries%2
            if self.deliveries==3:
                return 1
        return None

    def observe(self):
        image,d=self.canvas()
        for y,label,value,color in ((12,"Supply",self.resources,(220,180,60)),(38,"Capacity",self.capacity,(75,150,230)),
                                     (64,"Delivered",self.deliveries,(60,210,120))):
            d.text((8,y),label,fill="white")
            for index in range(value):
                d.rectangle((82+index*16,y,94+index*16,y+16),fill=color)
        d.text((8,118),f"Required capacity: {self.required}",fill="white")
        return Observation.from_image(image)
