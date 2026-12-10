"""Matched seeded exploration of native visual experience.

Counts affect exploratory action choice only, never reward or DQN targets.
Collection is episode-local; a persistent count ledger is changed only by
a verified, contiguous native trajectory. Evaluation uses the ordinary
frozen greedy neural policy without this explorer.
"""
from collections import Counter
from hashlib import sha256
import random

from .actions import ActionCapabilities
from .core import Action, Decision, Observation
from .long_horizon import _sequence
from .novelty import fingerprint
from .replay import MAX_TRANSITIONS
from .storage import canonical

ALGORITHMS=("dqn-active-v1","dqn-epsilon-control-v1")
MAX_STEPS=64


def _state(png):
    return fingerprint(Observation(png,0.))


class CollectionLedger:
    def __init__(self,caps,*,guided):
        if (type(caps) is not ActionCapabilities or caps.extended
                or not caps.keys or type(guided) is not bool):
            raise ValueError("Active collection requires exact key-only capabilities")
        self.caps,self.guided=caps,guided
        self.counts=Counter()
        self.global_counts=Counter()
        self.exact=set()
        self.frames=set()
        self.sessions=set()
        self.aliases={}
        self.steps=0
        self.episodes=0
        self.exploratory=0
        self.positive=0
        self.terminal=0
        self.positive_terminal=0
        self.reward=0.
        self.repeated=0

    def episode(self,policy,seed,epsilon):
        return Collector(self,policy,seed,epsilon)

    def commit(self,collector,rows,*,step_budget):
        if (type(collector) is not Collector or collector.ledger is not self
                or collector.consumed or collector.generation!=self.episodes
                or type(step_budget) is not int or not 1<=step_budget<=MAX_STEPS):
            raise ValueError("Invalid or stale collection episode")
        _sequence(rows)
        if (rows[0].session in self.sessions or rows[0].step!=0 or len(rows)!=len(collector.trace)
                or len(rows)>step_budget or not rows[-1].terminal and len(rows)!=step_budget
                or self.steps+len(rows)>MAX_TRANSITIONS):
            raise ValueError("Incomplete or oversized native collection trajectory")
        visits=[]
        for row,(before,state,key,explore) in zip(rows,collector.trace):
            if (before!=sha256(row.before).hexdigest() or state!=_state(row.before)
                    or key!=row.action or type(explore) is not bool):
                raise ValueError("Collection decision differs from native evidence")
            self.caps.authorize(Action(key))
            visits.append((before,state,key,sha256(row.after).hexdigest(),row.reward,row.terminal,explore))
        # Validate the full episode before mutating persistent counts.
        collector.consumed=True
        for before,state,key,after,reward,terminal,explore in visits:
            pair=state,key
            self.repeated+=int(self.counts[pair]>0)
            self.counts[pair]+=1
            self.global_counts[key]+=1
            self.exact.add((before,key))
            self.aliases.setdefault(pair,set()).add(before)
            self.frames.update((before,after))
            self.exploratory+=int(explore)
            self.positive+=int(reward>0)
            self.terminal+=int(terminal)
            self.reward+=reward
        self.sessions.add(rows[0].session)
        self.steps+=len(rows)
        self.episodes+=1
        self.positive_terminal+=int(rows[-1].terminal and sum(r.reward for r in rows)>0)
        return dict(actions=len(rows),exploratory=sum(v[-1] for v in visits),
                    native_positive_steps=sum(r.reward>0 for r in rows),
                    native_terminal=rows[-1].terminal)

    def exploration_choices(self,state,local,local_global):
        keys=self.caps.keys
        if not self.guided:
            return keys
        def rank(key):
            pair=state,key
            return (local[pair]+self.counts[pair],local_global[key]+self.global_counts[key])
        best=min(map(rank,keys))
        return tuple(k for k in keys if rank(k)==best)

    def diagnostics(self):
        raw=[[s,k,n] for (s,k),n in sorted(self.counts.items())]
        return dict(guided=self.guided,episodes=self.episodes,actions=self.steps,
                    exploratory_actions=self.exploratory,distinct_exact_frames=len(self.frames),
                    distinct_exact_state_actions=len(self.exact),
                    distinct_coarse_state_actions=len(self.counts),
                    distinct_coarse_states=len({s for s,_ in self.counts}),
                    aliased_coarse_state_actions=sum(len(v)>1 for v in self.aliases.values()),
                    max_exact_inputs_per_coarse_action=max(map(len,self.aliases.values()),default=0),
                    repeated_coarse_actions=self.repeated,
                    positive_native_steps=self.positive,terminal_episodes=self.terminal,
                    positive_terminal_episodes=self.positive_terminal,total_native_reward=self.reward,
                    action_counts=dict(sorted(self.global_counts.items())),
                    ledger_sha256=sha256(canonical(raw).encode()).hexdigest(),
                    intrinsic_reward=False,representation="spatial-8x6")


class Collector:
    def __init__(self,ledger,policy,seed,epsilon):
        if (tuple(policy.keys)!=ledger.caps.keys or type(seed) is not int or not 0<=seed<=10**9
                or type(epsilon) not in (int,float) or not 0<=epsilon<=1):
            raise ValueError("Invalid active collection policy scope")
        self.ledger,self.policy,self.epsilon=ledger,policy,epsilon
        self.generation=ledger.episodes
        self.rng=random.Random(seed)
        self.local=Counter()
        self.local_global=Counter()
        self.trace=[]
        self.consumed=False

    def decide(self,obs,allowed_keys,history,goal):
        if (tuple(allowed_keys)!=self.ledger.caps.keys or self.consumed
                or self.generation!=self.ledger.episodes or len(self.trace)>=MAX_STEPS):
            raise ValueError("Invalid collection action scope or episode state")
        if self.trace:
            before,_,key,_=self.trace[-1]
            if not history or (history[-1].get("before"),history[-1].get("key"),history[-1].get("after"))!=(before,key,obs.digest):
                raise ValueError("Collection decision history differs")
        state=fingerprint(obs)
        keys=self.ledger.caps.keys
        # Identical epsilon and tie-breaking RNG consumption in both arms,
        # independent of replay sampling and the set of tied actions.
        explore=self.rng.random()<self.epsilon
        draw=self.rng.random()
        if explore:
            choices=self.ledger.exploration_choices(state,self.local,self.local_global)
            key=choices[int(draw*len(choices))]
            decision=Decision(Action(key),"Under-visited visual action" if self.ledger.guided else "Uniform exploratory action")
        else:
            decision=self.policy.decide(obs,allowed_keys,history,goal)
            if type(decision.action) is not Action:
                raise ValueError("Collection greedy policy must return a key action")
            key=decision.action.key
        self.ledger.caps.authorize(decision.action)
        self.local[state,key]+=1
        self.local_global[key]+=1
        self.trace.append((obs.digest,state,key,explore))
        return decision

    def decide_action(self,obs,caps,history,goal):
        if caps!=self.ledger.caps:
            raise ValueError("Collection action scope differs")
        return self.decide(obs,caps.keys,history,goal)
