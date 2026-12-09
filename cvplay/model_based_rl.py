"""Native TD learning plus conservative empirical visual dynamics planning.

The model is an internal prediction table, not a simulator Environment.
Predictions can rank authorized actions but cannot supply native evidence.
Both ablation arms learn identical TD/model updates from their own collected
trajectories. Only the planning arm uses the bounded model lookahead.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import math
import random

from .actions import ActionCapabilities
from .core import Action, Decision, Observation
from .long_horizon import _sequence
from .novelty import fingerprint

GAMMA = .95
ALPHA = .3
HORIZON = 3
MIN_SUPPORT = 3
MIN_EPISODES = 2
MIN_FREQUENCY = .8
MAX_TRANSITIONS = 4096
MAX_KEYS = 32
MAX_STEPS = 64
MAX_EPISODE_BYTES = 32*1024*1024


def visual_state(png):
    return fingerprint(Observation(png,0.))


class Learner:
    def __init__(self,caps,*,planning,alpha=ALPHA):
        if (type(caps) is not ActionCapabilities or caps.extended
                or not 1<=len(caps.keys)<=MAX_KEYS or type(planning) is not bool
                or type(alpha) not in (int,float) or not 0<alpha<=1):
            raise ValueError("Model-based RL requires bounded key-only capabilities")
        self.caps,self.planning,self.alpha=caps,planning,alpha
        self.values={}
        self.outcomes=defaultdict(Counter)
        self.episode_support=Counter()
        self.observations=0
        self.updates=0
        self.predicted=0
        self.correct=0
        self.plan_actions=0
        self.plans={}

    def estimate(self,state,key):
        counts=self.outcomes.get((state,key),{})
        support=sum(counts.values())
        if support<MIN_SUPPORT or self.episode_support[state,key]<MIN_EPISODES:
            return None
        outcome,count=min(counts.items(),key=lambda item:(-item[1],item[0]))
        if count/support<MIN_FREQUENCY:
            return None
        return outcome

    def _plan(self):
        # Sparse finite-horizon dynamic programming. Use only supported
        # modal transitions; unsupported branches retain native TD values.
        # No recursion, rollout input or reward fabrication.
        supported={pair:self.estimate(*pair) for pair in self.outcomes}
        supported={pair:o for pair,o in supported.items() if o is not None}
        values=dict(self.values)
        for _ in range(HORIZON):
            best={}
            for (state,key),v in values.items():
                best[state]=max(best.get(state,-math.inf),v)
            backup={}
            for pair,(after,reward,terminal) in supported.items():
                if terminal:
                    backup[pair]=reward
                elif after in best:
                    backup[pair]=reward+GAMMA*best[after]
            values=dict(self.values)
            values.update(backup)
        self.plans=backup

    def episode(self,seed,*,training=False):
        return Policy(self,seed,training=training)

    def update(self,model,rows,*,step_budget):
        if (type(model) is not Policy or model.learner is not self or not model.training
                or model.consumed or model.generation!=self.updates):
            raise ValueError("Invalid or stale model-based episode")
        samples=model.verify(rows,step_budget=step_budget)
        if self.observations+len(samples)>MAX_TRANSITIONS:
            raise ValueError("Model-based native evidence budget exceeded")
        # Validate and reconstruct the entire trajectory before any mutation.
        model.consumed=True
        for state,key,after,reward,terminal in samples:
            pair=state,key
            future=0. if terminal else max(self.values.get((after,k),0.) for k in self.caps.keys)
            old=self.values.get(pair,0.)
            self.values[pair]=old+self.alpha*(reward+GAMMA*future-old)
            self.outcomes[pair][after,reward,terminal]+=1
        self.episode_support.update({(state,key) for state,key,*_ in samples})
        self.observations+=len(samples)
        self.updates+=1
        self.predicted+=model.metrics["predicted"]
        self.correct+=model.metrics["correct"]
        self.plan_actions+=model.metrics["planned"]
        if self.planning:
            self._plan()

    def snapshot(self):
        rows=[]
        for (state,key),counts in sorted(self.outcomes.items()):
            rows.append([state,key,self.values[state,key],self.episode_support[state,key],
                         [[a,r,t,n] for (a,r,t),n in sorted(counts.items())]])
        return dict(version=1,planning=self.planning,capabilities=self.caps.describe(),
                    observations=self.observations,updates=self.updates,rows=rows,
                    plans=[[s,k,v] for (s,k),v in sorted(self.plans.items())],
                    **({"alpha":self.alpha} if self.alpha!=ALPHA else {}))

    def diagnostics(self):
        return dict(observed_transitions=self.observations,state_actions=len(self.values),
                    supported_edges=sum(self.estimate(*pair) is not None for pair in self.outcomes),
                    planned_edges=len(self.plans),predicted=self.predicted,correct=self.correct,
                    planned_actions=self.plan_actions,horizon=HORIZON,min_support=MIN_SUPPORT,
                    min_episodes=MIN_EPISODES,
                    min_frequency=MIN_FREQUENCY,confidence_kind="empirical_frequency_not_calibrated",
                    predicted_native_authority=False)


class Policy:
    def __init__(self,learner,seed,*,training=False):
        if type(seed) is not int or not 0<=seed<=10**9 or type(training) is not bool:
            raise ValueError("Invalid model-based rollout seed")
        self.learner=learner
        self.training=training
        self.generation=learner.updates
        self.rng=random.Random(seed)
        self.visits=Counter()
        self.trace=[]
        self.consumed=False
        self.metrics=None

    def decide(self,obs,allowed_keys,history,goal):
        if (tuple(allowed_keys)!=self.learner.caps.keys or self.consumed
                or self.generation!=self.learner.updates or len(self.trace)>=MAX_STEPS):
            raise ValueError("Invalid model-based action scope or episode state")
        if self.trace:
            before,key,*_=self.trace[-1]
            if not history or (history[-1].get("before"),history[-1].get("key"),history[-1].get("after"))!=(before,key,obs.digest):
                raise ValueError("Model-based decision history differs")
        state=fingerprint(obs)
        keys=self.learner.caps.keys
        def score(key):
            pair=state,key
            value=self.learner.plans.get(pair,self.learner.values.get(pair,0.))
            return value-.25*self.visits[pair]
        explore=self.training and self.rng.random()<.25
        if explore:
            least=min(self.visits[state,key] for key in keys)
            key=self.rng.choice([k for k in keys if self.visits[state,k]==least])
        else:
            best=max(map(score,keys))
            key=self.rng.choice([k for k in keys if score(k)==best])
        action=Action(key)
        self.learner.caps.authorize(action)
        pair=state,key
        self.visits[pair]+=1
        predicted=self.learner.estimate(state,key)
        planned=not explore and pair in self.learner.plans
        self.trace.append((obs.digest,key,state,predicted,planned))
        return Decision(action,"Supported visual lookahead" if planned else "Native TD or bounded exploration")

    def decide_action(self,obs,caps,history,goal):
        if caps!=self.learner.caps:
            raise ValueError("Model-based action scope differs")
        return self.decide(obs,caps.keys,history,goal)

    def verify(self,rows,*,step_budget):
        if (self.generation!=self.learner.updates or self.consumed or type(step_budget) is not int
                or not 1<=step_budget<=MAX_STEPS or type(rows) not in (tuple,list)
                or len(rows)!=len(self.trace) or len(rows)>step_budget):
            raise ValueError("Model-based rollout does not match recorded actions")
        if not rows:
            self.metrics=dict(predicted=0,correct=0,planned=0,fallback=0,predicted_native_authority=False)
            return ()
        _sequence(rows)
        if rows[0].step!=0 or (not rows[-1].terminal and len(rows)!=step_budget):
            raise ValueError("Incomplete model-based native trajectory")
        if sum(len(r.before)+len(r.after) for r in rows)>MAX_EPISODE_BYTES:
            raise ValueError("Model-based rollout byte budget exceeded")
        samples=[]
        predicted=correct=planned=0
        for (before,key,state,estimate,used),row in zip(self.trace,rows):
            if (before!=sha256(row.before).hexdigest() or key!=row.action
                    or state!=visual_state(row.before) or estimate!=self.learner.estimate(state,key)
                    or (used and (state,key) not in self.learner.plans)):
                raise ValueError("Model-based proposal differs from native evidence")
            self.learner.caps.authorize(Action(key))
            after=visual_state(row.after)
            native=(after,row.reward,row.terminal)
            predicted+=int(estimate is not None)
            correct+=int(estimate is not None and estimate==native)
            planned+=int(used)
            samples.append((state,key,*native))
        self.metrics=dict(predicted=predicted,correct=correct,planned=planned,
                          fallback=len(rows)-planned,predicted_native_authority=False)
        return tuple(samples)
