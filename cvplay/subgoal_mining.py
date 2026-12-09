"""Mine short native-supported visual sequence candidates, not game rules.

Training and development memory stores contain descriptive projections of
verified training recordings. Replay of both frozen snapshots is required
before constructing a guarded offline candidate policy. No native desktop
execution, automatic promotion or inferred reward.
"""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .actions import capabilities_for
from .core import Action, Decision
from .knowledge_library import environments
from .qualification_v2 import _run
from .benchmarks import RandomBaseline
from .reasoning_artifacts import ReasoningArtifacts
from .replay import _caps
from .semantic_memory import VisualMemory, describe, digest, _separate
from .storage import Profile, canonical

KIND="visual-subgoals-v1"
MAX_LENGTH=4
MAX_CANDIDATES=64
MIN_EPISODES=2
TEST_SEEDS=tuple(range(200060000,200060004))
MAX_STEPS=24


def _state(frame):
    # Both approximate identities must agree. Still not semantic equality.
    return tuple(frame[1:])


def _window(rows):
    return tuple((_state(before),key,_state(after),reward,terminal)
                 for before,key,after,reward,terminal in rows)


def _snapshot(path):
    scope,episodes,_,_=VisualMemory(path).snapshot()
    caps=_caps(scope["capabilities"])
    if caps.extended or not caps.keys:
        raise ValueError("Subgoal mining requires a key-only environment")
    return scope,episodes,digest(dict(scope=scope,episodes=episodes))


def _patterns(episodes):
    support=defaultdict(set)
    for episode in episodes:
        rows=episode["transitions"]
        for end in range(1,len(rows)):
            if rows[end][3]<=0:
                continue
            for length in range(2,min(MAX_LENGTH,end+1)+1):
                window=rows[end-length+1:end+1]
                if (any(r[3]<0 for r in window) or
                        (_state(window[0][0])==_state(window[-1][2]) and not window[-1][4])):
                    continue
                support[_window(window)].add(episode["session"])
    ordered=sorted((p for p,sessions in support.items() if len(sessions)>=MIN_EPISODES),
                   key=lambda p:(-len(support[p]),len(p),canonical(p)))
    return ordered[:MAX_CANDIDATES]


def _attempt(rows,start,pattern):
    """Compare only observed attempts, stopping at first contradiction.

    A different chosen key is not a counterexample to its untried alternative.
    Once an initial key matches, a missing/different later key is an unknown
    continuation, never an inferred success or native failure.
    """
    for index,edge in enumerate(pattern):
        pos=start+index
        if pos>=len(rows) or rows[pos][1]!=edge[1]:
            return "unknown" if index else None
        if _window(rows[pos:pos+1])[0]!=edge:
            return "failure"
    return "success"


def _stats(episodes,pattern):
    counts=dict(success=0,failure=0,unknown=0)
    contributors=set()
    for episode in episodes:
        rows=episode["transitions"]
        # Count at most one result per exact starting frame/action per episode.
        # Retain the strongest contradiction instead of inflating repeat counts.
        outcomes={}
        for i,row in enumerate(rows):
            if _state(row[0])!=pattern[0][0] or row[1]!=pattern[0][1]:
                continue
            result=_attempt(rows,i,pattern)
            order={"success":0,"unknown":1,"failure":2}
            old=outcomes.get(row[0][0])
            if old is None or order[result]>order[old]:
                outcomes[row[0][0]]=result
        for result in outcomes.values():
            counts[result]+=1
            if result=="success":
                contributors.add(episode["session"])
    return dict(**counts,successful_episodes=len(contributors))


def _pass(stats):
    return stats["successful_episodes"]>=MIN_EPISODES and not stats["failure"] and not stats["unknown"]


def _build(training,development):
    _separate(training,development)
    scope,train,train_hash=_snapshot(training)
    other,dev,dev_hash=_snapshot(development)
    if scope!=other:
        raise ValueError("Subgoal memory scope differs")
    if ({ep["session"] for ep in train}&{ep["session"] for ep in dev}
            or {digest(ep["transitions"]) for ep in train}&{digest(ep["transitions"]) for ep in dev}):
        raise ValueError("Subgoal memory trajectory overlap")
    candidates=[]
    for pattern in _patterns(train):
        a,b=_stats(train,pattern),_stats(dev,pattern)
        candidates.append(dict(id=digest(pattern),pattern=pattern,training=a,development=b,
                               accepted=_pass(a) and _pass(b)))
    return dict(schema_version=1,scope=scope,training_sha256=train_hash,
                development_sha256=dev_hash,candidates=candidates,
                native_authority=False,action_authority=False,promotion=False,
                independent_seed_claim=False)


def fit(training,development,root):
    _separate(training,root)
    _separate(development,root)
    payload=_build(training,development)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def replay(training,development,root,ident):
    _separate(training,root)
    _separate(development,root)
    stored=ReasoningArtifacts(root).load(KIND,ident)
    rebuilt=_build(training,development)
    if canonical(rebuilt)!=canonical(stored):
        raise ValueError("Frozen subgoal memory evidence differs")
    return rebuilt


class GuardedPolicy:
    """One bounded sequence at a time; stop on ambiguity or any mismatch."""
    def __init__(self,payload,caps):
        if caps.extended or caps.describe()!=payload["scope"]["capabilities"]:
            raise ValueError("Guarded subgoal scope differs")
        self.caps=caps
        self.patterns=tuple(c["pattern"] for c in payload["candidates"] if c["accepted"])
        self.active=None
        self.index=0
        self.trace=[]
        self.stop=None

    def decide(self,obs,allowed_keys,history,goal):
        if tuple(allowed_keys)!=self.caps.keys:
            raise ValueError("Guarded subgoal action scope differs")
        if self.stop or len(self.trace)>=MAX_STEPS:
            return Decision(None,"Subgoal stopped")
        frame=describe(obs.png)
        current=(frame["spatial"],frame["relational"])
        if self.trace:
            before,edge=self.trace[-1]
            if (not history or (history[-1].get("before"),history[-1].get("key"),
                                history[-1].get("after"),history[-1].get("reward_source"))!=
                    (before,edge[1],obs.digest,"native") or
                    type(history[-1].get("reward")) not in (int,float) or
                    history[-1]["reward"]!=edge[3] or current!=edge[2] or edge[4]):
                self.stop="unexpected-native-transition"
                return Decision(None,self.stop)
            if self.index==len(self.active):
                self.active=None
        if self.active is None:
            matches=[p for p in self.patterns if p[0][0]==current]
            if not matches:
                self.stop="no-supported-subgoal"
                return Decision(None,self.stop)
            # Multiple nested observations of the same sequence are not
            # competing plans. Only use the longest when every alternative
            # is its exact prefix, including all expected native outcomes.
            longest=max(matches,key=len)
            if any(p!=longest[:len(p)] for p in matches):
                self.stop="ambiguous-subgoal"
                return Decision(None,self.stop)
            if len(longest)>MAX_STEPS-len(self.trace):
                self.stop="subgoal-budget"
                return Decision(None,self.stop)
            self.active=longest
            self.index=0
        edge=self.active[self.index]
        if current!=edge[0]:
            self.stop="subgoal-observation-mismatch"
            return Decision(None,self.stop)
        action=Action(edge[1])
        self.caps.authorize(action)
        self.trace.append((obs.digest,edge))
        self.index+=1
        return Decision(action,"Guarded native-supported visual subgoal")


def _audit(policy,rows):
    if len(policy.trace)!=len(rows):
        raise ValueError("Subgoal proposal differs from recorded actions")
    matches=0
    for index,((before,edge),row) in enumerate(zip(policy.trace,rows)):
        first,second=describe(row.before),describe(row.after)
        if row.reward_source!="native" or row.reward is None:
            raise ValueError("Subgoal evaluation requires native feedback")
        if before!=first["exact"] or edge[1]!=row.action:
            raise ValueError("Subgoal action differs from native recording")
        actual=((first["spatial"],first["relational"]),row.action,
                (second["spatial"],second["relational"]),row.reward,row.terminal)
        matches+=int(actual==edge)
        if actual!=edge and index!=len(rows)-1:
            raise ValueError("Subgoal continued after contradictory native observation")
    return dict(proposals=len(rows),matching_transitions=matches,
                mismatches=len(rows)-matches,stop=policy.stop)


def evaluate(training,development,root,ident,*,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit offline subgoal evaluation authorization required")
    payload=replay(training,development,root,ident)
    game=payload["scope"]["game"]
    factory=environments()[game]
    caps=capabilities_for(factory)
    reports=[]
    with TemporaryDirectory(prefix="cv-play-subgoals-") as directory:
        for index,seed in enumerate(TEST_SEEDS):
            policy=GuardedPolicy(payload,caps)
            pair={}
            for arm in (("candidate","random") if index%2==0 else ("random","candidate")):
                profile=Profile(Path(directory)/f"{index}-{arm}")
                row,rows,_=_run(factory,"Explore authorized visual subgoals",profile,seed,MAX_STEPS,
                                model=policy if arm=="candidate" else RandomBaseline(seed),
                                transitions=arm=="candidate")
                if arm=="candidate":
                    row["subgoals"]=_audit(policy,rows)
                pair[arm]=row
            if pair["candidate"]["initial_frame"]!=pair["random"]["initial_frame"]:
                raise ValueError("Subgoal evaluation initial observations differ")
            reports.append(pair)
    # Imported source recordings do not pin seeds. This is a separate
    # native rollout comparison, not a provably seed-disjoint holdout.
    summary={}
    for arm in ("candidate","random"):
        rows=[pair[arm] for pair in reports]
        summary[arm]=dict(episodes=len(rows),native_reward_episodes=sum(r["reward"] is not None for r in rows),
                          mean_native_return=(sum(r["reward"] for r in rows)/len(rows)
                                              if all(r["reward"] is not None for r in rows) else None),
                          positive_terminals=sum(r["terminal"] and r["reward"] is not None and r["reward"]>0 for r in rows),
                          abstentions=sum(r["abstained"] for r in rows),actions=sum(r["steps"] for r in rows))
    return dict(artifact=ident,game=game,seeds=list(TEST_SEEDS),max_steps=MAX_STEPS,
                accepted_candidates=sum(c["accepted"] for c in payload["candidates"]),
                results=reports,summary=summary,independent_seed_claim=False,native_authority=False,
                action_authority=False,promotion=False)
