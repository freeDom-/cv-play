"""Bounded owner-thread telemetry; observations are not causal reward evidence."""
from collections import Counter
import time


class SessionTelemetry:
    def __init__(self, *, sample_limit=0):
        self.captures=Counter()
        self.timings={}
        self.actions=Counter()
        self.rewards=Counter()
        self.effects=Counter()
        self.sample_limit=sample_limit
        self.samples={}

    def timed(self,kind,fn, *, clock=None, intervals=None):
        clock=time.monotonic if clock is None else clock
        start=clock()
        try:
            result=fn()
        except BaseException:
            self.record_duration(kind,start,clock())
            raise
        end=clock()
        self.record_duration(kind,start,end)
        if intervals is not None:
            intervals[kind]=(start,end)
        if kind in ("capture","recapture","post_capture"):
            self.captures[kind]+=1
        return result

    def record_duration(self,kind,start,end):
        duration=max(0.,(end-start)*1000)
        row=self.timings.setdefault(kind,[0,0.,0.])
        row[0]+=1
        row[1]+=duration
        row[2]=max(row[2],duration)
        if self.sample_limit:
            samples=self.samples.setdefault(kind,[])
            if len(samples) >= self.sample_limit:
                raise RuntimeError("Timing sample limit exceeded")
            samples.append(duration)

    def action(self,source,outcome):
        self.actions[source]+=1
        reward=outcome.reward
        if reward is None:
            self.rewards["unknown"]+=1
        else:
            self.rewards["known"]+=1
            self.rewards["positive" if reward>0 else "negative" if reward<0 else "zero"]+=1

    def effect(self,before,after):
        self.effects["paired"]+=1
        self.effects["changed" if before.digest!=after.digest else "unchanged"]+=1

    def describe(self):
        return dict(version=1,captures={k:self.captures[k] for k in ("capture","recapture","post_capture")},
            action_sources=dict(self.actions),
            rewards={k:self.rewards[k] for k in ("known","unknown","positive","negative","zero")},
            visual_effects=dict(paired=self.effects["paired"],changed=self.effects["changed"],unchanged=self.effects["unchanged"],
                                causal=False,reward_inferred=False),
            timings_ms={k:dict(samples=v[0],mean=round(v[1]/v[0],3),maximum=round(v[2],3))
                        for k,v in self.timings.items()},
            game_delivery_verified=False,automatic_promotion=False)
