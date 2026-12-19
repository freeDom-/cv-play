"""Bounded visual-region reward learning for explicitly authorized offline sessions.

No game labels, hidden state, goal colors, model calls, native desktop actions,
or automatic champion promotion. Only completed, paired native outcomes may be
committed to the separate Live Play learning ledger.
"""
from collections import Counter,defaultdict
from contextlib import closing
from itertools import permutations
import json
import math
import re

from .actions import ActionCapabilities,ExtendedAction,action_dict
from .core import Observation
from .relative import RelativeSkill,regions
from .storage import canonical

MAX_TRIALS=8192
MAX_CONTEXTS=128
MAX_REGIONS=12
MAX_EPISODE_ACTIONS=32
MIN_POSITIVE=2
VARIANTS=("relative-v1","mixed-v2")


def policy_name(variant):
    if variant not in VARIANTS:
        raise ValueError("Invalid live learning variant")
    return "relative-reward-v1" if variant=="relative-v1" else "mixed-reward-v2"


def _offline_learning_environments(variant, *, workflow="cli"):
    from .knowledge_library import environments

    factories = environments()
    if workflow == "cli" and variant == "mixed-v2":
        from .mixed_menu_fixture import GAME, RelocatedMenuPuzzle

        # This fixed fixture is deliberately absent from the shared user-game,
        # dashboard, catalog, and knowledge-library registries.
        return {**factories, GAME: RelocatedMenuPuzzle}
    return factories


SESSION=re.compile(r"[a-f0-9]{32}")
DIGEST=re.compile(r"[a-f0-9]{64}")


def visual_context(visible):
    return canonical(sorted(list(r.color) for r in visible))


def candidates(obs,caps):
    """Enumerate uniquely resolved observed regions, not fixed coordinates."""
    context,pool,_=candidate_diagnostics(obs,caps)
    return context,pool


def candidate_diagnostics(obs,caps):
    """Same v1 proposal pool, plus bounded non-authoritative diagnostics."""
    visible=regions(obs)
    context=visual_context(visible)
    colors=Counter(r.color for r in visible)
    unique=sum(r.valid and colors[r.color]==1 for r in visible)
    diagnostic=dict(regions=len(visible),ambiguous_color_groups=sum(n>1 for n in colors.values()),
                    invalid_samples=sum(not r.valid for r in visible),unique_valid_regions=unique,
                    candidate_count=0,reason_code=None,
                    unsupported_action_kinds=sorted((set(caps.extended)-{"click","drag"})|
                                                    ({"tap"} if caps.keys else set())))
    if len(visible)>MAX_REGIONS:
        diagnostic["reason_code"]="region_limit"
        return context,(),diagnostic
    points=tuple(r.point for r in visible if r.valid)
    actions=[]
    if "click" in caps.extended:
        actions.extend(ExtendedAction("click",point=p,button=b)
                       for p in points for b in caps.buttons)
    if "drag" in caps.extended:
        actions.extend(ExtendedAction("drag",point=p,end=q,button=b,duration_ms=250)
                       for p,q in permutations(points,2) for b in caps.buttons)
    rules={}
    for action in actions:
        caps.authorize(action)
        skill=RelativeSkill.from_action(obs,action,visible=visible)
        if skill is not None:
            rules[canonical(skill.to_dict())]=action
    pool=tuple(sorted(rules.items()))
    diagnostic["candidate_count"]=len(pool)
    if not pool:
        if not set(caps.extended)&{"click","drag"}:
            code="unsupported_action_family"
        elif not visible:
            code="no_visible_region"
        elif not unique:
            code="ambiguous_regions" if diagnostic["ambiguous_color_groups"] else "invalid_region_samples"
        elif "click" not in caps.extended and unique<2:
            code="insufficient_distinct_drag_anchors"
        else:
            code="no_resolvable_relative_action"
        diagnostic["reason_code"]=code
    return context,pool,diagnostic


def _validate_context(value,variant="relative-v1"):
    if variant=="mixed-v2":
        from .mixed_live_context import validate_context
        validate_context(value)
        return
    if type(value) is not str or len(value)>2048:
        raise ValueError("Invalid live learning context")
    colors=json.loads(value)
    if (type(colors) is not list or not 1<=len(colors)<=MAX_REGIONS
            or any(type(c) is not list or len(c)!=3 or any(type(v) is not int or not 0<=v<=7 for v in c) for c in colors)
            or colors!=sorted(colors) or canonical(colors)!=value):
        raise ValueError("Invalid live learning context")


def _validate_rule(value,caps,variant="relative-v1"):
    if variant=="mixed-v2":
        from .mixed_live_actions import validate_mixed_rule
        validate_mixed_rule(value,caps)
        return
    if type(value) is not str or len(value)>4096:
        raise ValueError("Invalid live learning rule")
    skill=RelativeSkill.parse(json.loads(value))
    caps.authorize(skill.action)
    if canonical(skill.to_dict())!=value:
        raise ValueError("Noncanonical live learning rule")


def _counts(rows):
    counts=defaultdict(Counter)
    positive_seeds=defaultdict(set)
    for context,rule,reward,seed in rows:
        counts[context,rule]["positive" if reward>0 else "nonpositive"]+=1
        if reward>0:
            positive_seeds[context,rule].add(seed)
    return counts,positive_seeds


class RegionLearner:
    """A session-local learner, with an immutable baseline plus staged trials."""
    def __init__(self,caps,rows=(),*,frozen=False,variant="relative-v1"):
        self.policy_name=policy_name(variant)
        self.variant=variant
        if (type(caps) is not ActionCapabilities or not set(caps.extended)&{"click","drag"}
                or type(frozen) is not bool):
            raise ValueError("Invalid live learning scope")
        self.caps=caps
        self.frozen=frozen
        self.causal=None
        if variant=="mixed-v2":
            from .mixed_live_context import CausalContext
            self.causal=CausalContext()
        self.counts,self.positive_seeds=_counts(rows)
        self.pending=[]
        self.reason=None
        self.proposal_diagnostics=None
        self.abstention_code=None
        self.started=False
        self.actions=0
        self.last=None
        self.positive=0
        self.nonpositive=0
        self.unknown=0
        self.kinds=defaultdict(Counter)

    def start(self):
        if self.started:
            raise ValueError("Live learner is single-use")
        self.started=True

    def proposal_pool(self,obs):
        if self.causal is None:
            return candidate_diagnostics(obs,self.caps)
        from .mixed_live_actions import mixed_candidates
        context=self.causal.describe(obs)
        pool,diagnostic=mixed_candidates(obs,self.caps)
        diagnostic["reason_code"]="region_limit" if context is None else (
            None if pool else diagnostic["pointer"]["reason_code"])
        if context is None:
            diagnostic["unusable_candidates"]=diagnostic["candidate_count"]
            diagnostic["candidate_count"]=0
            pool=()
        return context,pool,diagnostic

    def propose(self,obs,caps):
        if caps!=self.caps:
            raise ValueError("Live learning capability scope changed")
        if self.reason is not None:
            return None
        context,pool,diagnostic=self.proposal_pool(obs)
        self.proposal_diagnostics=diagnostic
        if not pool:
            self.abstention_code=diagnostic["reason_code"]
            self.reason="no unambiguous relative proposal" if self.causal is None else "no bounded mixed proposal"
            return None
        known=[(rule,a) for rule,a in pool if self.counts.get((context,rule),{}).get("positive",0)>0
               and not self.counts.get((context,rule),{}).get("nonpositive",0)]
        diagnostic["positive_nonconflicting_candidates"]=len(known)
        if self.frozen:
            known=[(rule,a) for rule,a in known if len(self.positive_seeds[context,rule])>=MIN_POSITIVE]
            diagnostic["qualified_candidates"]=len(known)
            if not known:
                self.abstention_code="no_qualified_rule"
                self.reason="no qualified relative rule" if self.causal is None else "no qualified mixed rule"
                return None
        if known:
            rule,action=min(known,key=lambda x:(-self.counts[context,x[0]]["positive"],x[0]))
        else:
            rule,action=min(pool,key=lambda x:(sum(self.counts.get((context,x[0]),{}).values()),x[0]))
        caps.authorize(action)
        self.last=(obs.digest,context,rule,action)
        return action

    def observe(self,before,action,after,outcome):
        self.caps.authorize(action)
        if type(outcome.terminal) is not bool:
            raise ValueError("Invalid live learning terminal status")
        if self.last is None or self.last[0]!=before.digest or self.last[3]!=action:
            raise RuntimeError("Live learning proposal does not match dispatched observation")
        if self.actions>=MAX_EPISODE_ACTIONS:
            raise RuntimeError("Live learning action budget exceeded")
        _,context,rule,_=self.last
        self.last=None
        self.actions+=1
        reward=outcome.reward
        if reward is None:
            self.unknown+=1
            self.reason="unknown offline reward"
            self.abstention_code="unknown_reward"
        elif type(reward) not in (int,float) or not math.isfinite(reward) or abs(reward)>1e6:
            raise ValueError("Invalid live learning reward")
        else:
            positive=reward>0
            self.positive+=int(positive)
            self.nonpositive+=int(not positive)
            self.kinds[action_dict(action)["kind"]]["positive" if positive else "nonpositive"]+=1
            if not self.frozen:
                self.pending.append((self.actions-1,before.digest,after.digest,context,rule,action.key,reward,int(outcome.terminal)))
                self.counts[context,rule]["positive" if positive else "nonpositive"]+=1
            if self.causal is not None:
                self.causal.advance(action,reward,self.caps)
        return dict(frame_changed=before.digest!=after.digest, reward=reward,
                    offline_reward_observed=reward is not None,learning_staged=reward is not None and not self.frozen,
                    reward_source="native" if reward is not None else "unknown",
                    native_evidence=False,causal=False,reward_inferred=False)

    def report(self):
        return dict(policy=self.policy_name,frozen=self.frozen,actions=self.actions,positive=self.positive,
                    nonpositive=self.nonpositive,unknown=self.unknown,by_kind={k:dict(positive=v["positive"],nonpositive=v["nonpositive"]) for k,v in self.kinds.items()},
                    staged_trials=len(self.pending),stop_reason=self.reason,abstention_code=self.abstention_code,
                    proposal_diagnostics=None if self.proposal_diagnostics is None else dict(self.proposal_diagnostics),
                    automatic_promotion=False)


class LearningLedger:
    """Append-only episode transactions, separate from reviewed skill versions."""
    def __init__(self,profile,game,caps,*,read_only=False,variant="relative-v1",workflow="cli",moving_domain=None):
        self.policy_name=policy_name(variant)
        self.variant=variant
        from .actions import capabilities_for
        root=profile.root
        if any(p.is_symlink() for p in (root,root/"sessions",root/"knowledge.sqlite3",
                                        root/"knowledge.sqlite3-wal",root/"knowledge.sqlite3-shm",root/"knowledge.sqlite3-journal")):
            raise ValueError("Live learning requires local profile files")
        factory=_offline_learning_environments(variant,workflow=workflow).get(game)
        if factory is None or capabilities_for(factory)!=caps or not set(caps.extended)&{"click","drag"}:
            raise ValueError("Live learning requires a registered offline pointer game")
        if type(read_only) is not bool:
            raise ValueError("Invalid live learning access mode")
        self.appearance = None
        if moving_domain is not None:
            from . import moving_appearance_scope
            from .moving import APPEARANCE_DOMAIN, MovingPuzzle
            if (moving_domain != APPEARANCE_DOMAIN or game != "moving" or variant != "mixed-v2"
                    or workflow != "cli" or factory is not MovingPuzzle or caps != moving_appearance_scope.CAPS):
                raise ValueError("Appearance learning is restricted to the owned Moving mixed CLI")
            self.appearance = moving_appearance_scope
        else:
            profile.check_environment(game)
            if not read_only:
                profile.bind_environment(game)
        self.read_only=read_only
        self.profile,self.game,self.caps=profile,game,caps
        self.scope=(self.appearance.SCOPE if self.appearance else
                    canonical(dict(version=1 if variant=="relative-v1" else 2,game=game,capabilities=caps.describe())))
        if self.appearance:
            with closing(profile.connect()) as db,db:
                self.appearance.initialize(db, read_only=read_only)
        if read_only:
            return
        with closing(profile.connect()) as db,db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS live_learning_episodes (
                    scope TEXT NOT NULL, session TEXT PRIMARY KEY, seed INTEGER NOT NULL,
                    steps INTEGER NOT NULL, UNIQUE(scope,seed));
                CREATE TABLE IF NOT EXISTS live_learning_trials (
                    session TEXT NOT NULL, step INTEGER NOT NULL, before_hash TEXT NOT NULL,
                    after_hash TEXT NOT NULL, context TEXT NOT NULL, rule TEXT NOT NULL,
                    action TEXT NOT NULL, reward REAL NOT NULL, terminal INTEGER NOT NULL,
                    PRIMARY KEY(session,step), FOREIGN KEY(session) REFERENCES live_learning_episodes(session));
                CREATE TABLE IF NOT EXISTS live_learning_cursor (
                    scope TEXT PRIMARY KEY, next_seed INTEGER NOT NULL);
            """)

    def reserve(self,count,*,initial_seed=None,batch=None,appearance=None):
        if self.read_only:
            raise ValueError("Frozen learning ledger is read-only")
        if type(count) is not int or not 1<=count<=8:
            raise ValueError("Invalid live learning seed count")
        if initial_seed is not None and (type(initial_seed) is not int or
                not ((310000000 if self.variant=="relative-v1" else 320000000)<=initial_seed<=(319999999 if self.variant=="relative-v1" else 329999999)-count+1
                     or 330000000<=initial_seed<=339999999-count+1)):
            raise ValueError("Invalid independent learning seed start")
        with closing(self.profile.connect()) as db,db:
            db.execute("BEGIN IMMEDIATE")
            if self.appearance:
                return self.appearance.reserve(db,count,initial_seed,batch,appearance)
            row=db.execute("SELECT next_seed FROM live_learning_cursor WHERE scope=?",(self.scope,)).fetchone()
            if initial_seed is not None and (row is not None or db.execute(
                    "SELECT 1 FROM live_learning_episodes WHERE scope=? LIMIT 1",(self.scope,)).fetchone()):
                raise ValueError("Independent learning seed start requires a fresh ledger")
            start=row[0] if row else (initial_seed if initial_seed is not None else (300000000 if self.variant=="relative-v1" else 320000000))
            if type(start) is not int or not 300000000<=start<=400000000-count:
                raise ValueError("Live learning seed space exhausted")
            db.execute("INSERT OR REPLACE INTO live_learning_cursor VALUES (?,?)",(self.scope,start+count))
        return start

    def snapshot(self):
        with closing(self.profile.connect()) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            if self.appearance:
                return self.appearance.snapshot(db)[:2]
            return _snapshot(db,self.scope,self.caps,self.variant)

    def rows(self):
        return self.snapshot()[0]

    def training_frames(self):
        with closing(self.profile.connect()) as db:
            db.execute("PRAGMA query_only=ON")
            if self.appearance:
                db.execute("BEGIN")
                records=self.appearance.snapshot(db,frames=True)[3]
                return frozenset(h for h,step in records if step==0),frozenset(h for h,step in records)
            rows=db.execute("""SELECT t.before_hash,t.step FROM live_learning_trials t
                JOIN live_learning_episodes e ON e.session=t.session WHERE e.scope=?
                ORDER BY e.seed,t.step LIMIT ?""",(self.scope,MAX_TRIALS+1)).fetchall()
        if len(rows)>MAX_TRIALS or any(type(h) is not str or not DIGEST.fullmatch(h) or type(step) is not int or not 0<=step<MAX_EPISODE_ACTIONS for h,step in rows):
            raise ValueError("Invalid live learning frame identities")
        return frozenset(h for h,step in rows if step==0),frozenset(h for h,step in rows)

    def learner(self,*,frozen=False):
        return RegionLearner(self.caps,self.rows(),frozen=frozen,variant=self.variant)

    def summary(self):
        return self.snapshot()[1]

    def commit(self,session,seed,policy,report,*,cancelled=None,appearance=None,batch=None,ordinal=None):
        """Only called by the registered offline runner after a complete log.

        Verify the recorded action/result sequence and frame hashes against the
        staged outcomes before committing. A crash before commit leaves raw logs,
        not partial rule statistics.
        """
        from .replay import _read,_frame,_action,MAX_LOG_BYTES
        if self.read_only:
            raise ValueError("Frozen learning ledger is read-only")
        if cancelled is not None and not callable(cancelled):
            raise ValueError("Invalid learning commit cancellation callback")
        if cancelled is not None and cancelled():
            raise InterruptedError("Offline learning cancelled before evidence commit")
        if (type(session) is not str or not SESSION.fullmatch(session) or type(seed) is not int
                or not 300000000<=seed<400000000 or type(policy) is not RegionLearner
                or policy.caps!=self.caps or policy.variant!=self.variant or policy.frozen or policy.unknown
                or not policy.pending or len(policy.pending)!=policy.actions
                or report.get("actions")!=policy.actions or report.get("stop") in ("cancelled","error","interrupted")):
            raise ValueError("Incomplete or unqualified live learning episode")
        if self.appearance:
            from .moving import APPEARANCES, APPEARANCE_DOMAIN, frame_has_appearance
            if (type(appearance) is not str or appearance not in APPEARANCES
                    or type(batch) is not str or not SESSION.fullmatch(batch)
                    or type(ordinal) is not int or not 1<=ordinal<=8
                    or not self.appearance.LOW_SEED<=seed<self.appearance.END_SEED):
                raise ValueError("Invalid Moving appearance commit scope")
        path=self.profile.root/"sessions"/session
        events=[json.loads(line) for line in _read(path/"events.jsonl",MAX_LOG_BYTES).splitlines()]
        contexts=[e for e in events if e.get("event")=="session_context"]
        configs=[e for e in events if e.get("event")=="configuration"]
        if (not events or events[-1].get("event")!="session_end" or len(contexts)!=1
                or contexts[0].get("environment")!=self.game or contexts[0].get("seed")!=seed
                or contexts[0].get("learning_authorized") is not True or contexts[0].get("mode")!="learn"
                or contexts[0].get("learning_variant","relative-v1")!=self.variant
                or len(configs)!=1 or configs[0].get("exploration")!=self.policy_name
                or configs[0].get("learning") is not True or configs[0].get("action_capabilities")!=self.caps.describe()
                or configs[0].get("max_requests")!=0
                or any(e.get("event") in ("session_error","action_skipped") for e in events)
                or events[-1].get("steps")!=policy.actions or events[-1].get("reward")!=sum(r[6] for r in policy.pending)
                or events[-1].get("terminal") is not bool(policy.pending[-1][-1]) or events[-1].get("stop")!=report.get("stop")):
            raise ValueError("Live learning recording is incomplete")
        if self.appearance and (
                contexts[0].get("moving_domain")!=APPEARANCE_DOMAIN or contexts[0].get("moving_appearance")!=appearance
                or contexts[0].get("batch_id")!=batch or type(contexts[0].get("episode")) is not int
                or contexts[0].get("episode")!=ordinal):
            raise ValueError("Recorded Moving appearance reservation differs")
        initial=[e for e in events if e.get("event")=="initial_observation"]
        if len(initial)!=1 or initial[0].get("terminal") is not False:
            raise ValueError("Invalid live learning initial observation")
        _frame(path,initial[0].get("frame"),policy.pending[0][1])
        pairs=[e for e in events if e.get("event") in ("action_request","action_result")]
        if len(pairs)!=2*policy.actions:
            raise ValueError("Live learning recording action count differs")
        verifier=RegionLearner(self.caps,variant=self.variant)
        for i,row in enumerate(policy.pending):
            step,before,after,context,rule,key,reward,terminal=row
            req,res=pairs[2*i:2*i+2]
            if (step!=i or not DIGEST.fullmatch(before) or not DIGEST.fullmatch(after)
                    or req.get("event")!="action_request" or res.get("event")!="action_result"
                    or req.get("step")!=i or res.get("step")!=i or req.get("key")!=key
                    or res.get("reward")!=reward or res.get("reward_source")!="native"
                    or res.get("terminal") is not bool(terminal) or (terminal and i!=policy.actions-1)):
                raise ValueError("Live learning recording differs from staged outcome")
            _validate_context(context,self.variant)
            _validate_rule(rule,self.caps,self.variant)
            action=_action(key,self.caps)
            frame=_frame(path,req.get("before"),before)
            obs=Observation(frame,0)
            observed_context,pool,_=verifier.proposal_pool(obs)
            if observed_context!=context or dict(pool).get(rule)!=action or req.get("action")!=action_dict(action):
                raise ValueError("Live learning rule differs from recorded visual action")
            after_frame=_frame(path,res.get("after"),after)
            if self.appearance:
                self.appearance.check_context(observed_context,appearance)
                if not all(frame_has_appearance(data,appearance) for data in (frame,after_frame)):
                    raise ValueError("Recorded frame differs from the named Moving appearance")
            if verifier.causal is not None:
                verifier.causal.advance(action,reward,self.caps)
            if i and before!=policy.pending[i-1][2]:
                raise ValueError("Noncontiguous live learning recording")
        with closing(self.profile.connect()) as db,db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            if self.appearance:
                self.appearance.bind(db)
            else:
                cursor=db.execute("SELECT next_seed FROM live_learning_cursor WHERE scope=?",(self.scope,)).fetchone()
                if cursor is None or seed>=cursor[0]:
                    raise ValueError("Live learning seed was not reserved")
                if db.execute("SELECT 1 FROM live_learning_episodes WHERE session=? OR (scope=? AND seed=?)",(session,self.scope,seed)).fetchone():
                    raise ValueError("Live learning episode already committed")
                existing=db.execute("""SELECT COUNT(*),COUNT(DISTINCT t.context) FROM live_learning_trials t
                    JOIN live_learning_episodes e ON e.session=t.session WHERE e.scope=?""",(self.scope,)).fetchone()
                contexts={r[0] for r in db.execute("""SELECT DISTINCT t.context FROM live_learning_trials t
                    JOIN live_learning_episodes e ON e.session=t.session WHERE e.scope=?""",(self.scope,))}
                if existing[0]+len(policy.pending)>MAX_TRIALS or len(contexts|{r[3] for r in policy.pending})>MAX_CONTEXTS:
                    raise ValueError("Live learning capacity exceeded")
            if cancelled is not None and cancelled():
                raise InterruptedError("Offline learning cancelled before evidence commit")
            db.execute("INSERT INTO live_learning_episodes VALUES (?,?,?,?)",(self.scope,session,seed,policy.actions))
            db.executemany("INSERT INTO live_learning_trials VALUES (?,?,?,?,?,?,?,?,?)",[(session,*r) for r in policy.pending])
            if self.appearance:
                self.appearance.consume(db,seed,batch,ordinal,appearance,session)
                summary=self.appearance.snapshot(db)[1]
            else:
                _,summary=_snapshot(db,self.scope,self.caps,self.variant)
        return summary


def _snapshot(db,scope,caps,variant="relative-v1"):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='live_learning_episodes'").fetchone():
        return (),dict(episodes=0,trials=0,positive=0,nonpositive=0,contexts=0,hypotheses=0,
                       qualified_rules=0,conflicting_rules=0,automatic_promotion=False)
    rows=db.execute("""SELECT CASE WHEN length(t.context)<=2048 THEN t.context END,
        CASE WHEN length(t.rule)<=4096 THEN t.rule END,t.reward,e.seed FROM live_learning_trials t
        JOIN live_learning_episodes e ON e.session=t.session WHERE e.scope=?
        ORDER BY e.seed,t.step LIMIT ?""",(scope,MAX_TRIALS+1)).fetchall()
    if len(rows)>MAX_TRIALS or len({r[0] for r in rows})>MAX_CONTEXTS:
        raise ValueError("Live learning ledger exceeds limits")
    for context,rule,reward,seed in rows:
        _validate_context(context,variant)
        _validate_rule(rule,caps,variant)
        if type(seed) is not int or not 300000000<=seed<400000000:
            raise ValueError("Invalid stored live learning seed")
        if type(reward) not in (int,float) or not math.isfinite(reward) or abs(reward)>1e6:
            raise ValueError("Invalid stored live learning reward")
    counts,positive_seeds=_counts(rows)
    episodes,steps=db.execute("SELECT COUNT(*),COALESCE(SUM(steps),0) FROM live_learning_episodes WHERE scope=?",(scope,)).fetchone()
    if steps!=len(rows) or not 0<=episodes<=len(rows):
        raise ValueError("Incomplete committed live learning ledger")
    return tuple(rows),dict(episodes=episodes,trials=len(rows),positive=sum(r[2]>0 for r in rows),
                nonpositive=sum(r[2]<=0 for r in rows),contexts=len({r[0] for r in rows}),hypotheses=len(counts),
                qualified_rules=sum(len(positive_seeds[k])>=MIN_POSITIVE and not v["nonpositive"] for k,v in counts.items()),
                conflicting_rules=sum(bool(v["positive"] and v["nonpositive"]) for v in counts.values()),automatic_promotion=False)


def read_summary(db,game,caps):
    """Read-only dashboard snapshot; never initialize a ledger on viewing."""
    if game=="windows" or not set(caps.extended)&{"click","drag"}:
        return None
    scope=canonical(dict(version=1,game=game,capabilities=caps.describe()))
    return _snapshot(db,scope,caps)[1]


def read_overview(db,game,caps,*,variant="relative-v1"):
    """Read-only bounded hypothesis detail, never a playable catalog."""
    if game=="windows" or not set(caps.extended)&{"click","drag"}:
        return None,[]
    policy_name(variant)
    scope=canonical(dict(version=1 if variant=="relative-v1" else 2,game=game,capabilities=caps.describe()))
    rows,summary=_snapshot(db,scope,caps,variant)
    counts,seeds=_counts(rows)
    def qualified(key):
        return len(seeds[key])>=MIN_POSITIVE and not counts[key]["nonpositive"]
    ordered=sorted(counts,key=lambda k:(not qualified(k),-counts[k]["positive"],-counts[k]["nonpositive"],k))[:32]
    return summary,[dict(context=json.loads(key[0]),rule=json.loads(key[1]),positive=counts[key]["positive"],
                nonpositive=counts[key]["nonpositive"],positive_seeds=len(seeds[key]),qualified=qualified(key),
                authority="offline-hypothesis",promotion=False) for key in ordered]
