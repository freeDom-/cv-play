"""Bounded visual exploration without inferred native rewards or automatic restart."""
from collections import Counter, deque
from itertools import islice

from .actions import ActionCapabilities, ExtendedAction
from .core import Action
from .discovery import proposals
from .novelty import fingerprint
from .native_visual_state import NativeVisualStates

MAX_ACTIONS = 32
MAX_SECONDS = 30
MAX_PROPOSALS = 32
MAX_STAGNANT = 4


class VisualExplorer:
    """One explicitly supervised session, observation-only candidate selection.

    Coarse visual state is an exploration heuristic. An observed visual change
    is not necessarily progress, and no positive native reward is inferred.
    Proposals do not update trial counts until the owner records the outcome.
    """
    def __init__(self, caps, *, hints=None, adaptive=False, stagnation_limit=4):
        if type(caps) is not ActionCapabilities or not (caps.keys or caps.extended):
            raise ValueError("Invalid visual exploration scope")
        if hints is not None:
            from .operator_demonstrations import CandidateHints
            if type(hints) is not CandidateHints or hints.caps != caps:
                raise ValueError("Invalid offline operator hints")
        if type(adaptive) is not bool or type(stagnation_limit) is not int or not 1<=stagnation_limit<=32:
            raise ValueError("Invalid adaptive exploration settings")
        if adaptive and (hints is not None or not caps.keys or caps.buttons or set(caps.extended)-{"hold"}):
            raise ValueError("Adaptive native exploration requires keys and optional authorized holds")
        self.adaptive=adaptive
        self.visual_states=NativeVisualStates() if adaptive else None
        self.stagnation_limit=stagnation_limit
        self.hints = hints
        self.hint_actions = 0
        self.caps = caps
        self.visits = Counter()
        self.global_visits = Counter()
        self.states = set()
        self.recent = deque(maxlen=8)
        self.stagnant = 0
        self.unchanged_holds=0
        self.changed = 0
        self.coarse_changed = 0
        self.actions = 0
        self.reason = None
        self.started = False

    def start(self):
        if self.started:
            raise ValueError("Visual exploration policy is single-use")
        self.started = True

    def state(self, obs, *, remember=False):
        if self.visual_states is not None:
            return self.visual_states.identify(obs, remember=remember)
        return fingerprint(obs)

    def propose(self, obs, caps):
        if caps != self.caps:
            raise ValueError("Visual exploration capability scope changed")
        if self.reason is not None:
            return None
        state = self.state(obs)
        if self.actions >= MAX_ACTIONS:
            self.reason = "exploration action budget"
            return None
        if not self.adaptive and self.stagnant >= MAX_STAGNANT:
            self.reason = "visual stagnation"
            return None
        if not self.adaptive and len(self.recent) == 8 and self.recent.count(state) >= 4:
            self.reason = "repeated visual cycle"
            return None
        # Key-only native input does not require connected-component analysis.
        if self.adaptive:
            # Try every authorized tap before optional explicitly authorized holds.
            # Never expand the scope or repeat the same action in this state.
            taps=tuple(Action(key) for key in caps.keys)
            holds=tuple(ExtendedAction("hold",keys=(key,),duration_ms=ms)
                        for ms in (125,250,500) for key in caps.keys) if "hold" in caps.extended else ()
            pool=taps+holds
            untested_taps=[a for a in taps if not self.visits[state,a.key]]
            if untested_taps:
                return min(untested_taps,key=lambda a:self.global_visits[a.key])
            if not holds:
                self.reason="visual stagnation after scoped taps" if self.stagnant else "no untested scoped action in visual state"
                return None
            if self.unchanged_holds>=self.stagnation_limit:
                self.reason="visual stagnation after authorized holds"
                return None
            if len(self.recent)==8 and self.recent.count(state)>=4 and self.stagnant==0:
                self.reason="repeated visual cycle after scoped taps"
                return None
        else:
            pool = (tuple(islice((Action(key) for key in caps.keys), MAX_PROPOSALS))
                    if not caps.extended else tuple(islice(proposals(obs, caps), MAX_PROPOSALS)))
        untested = [a for a in pool if not self.visits[state, a.key]]
        if not untested:
            self.reason = "no untested scoped action in visual state"
            return None
        hint = self.hints.propose(obs) if self.hints is not None else None
        action = hint if hint in untested else min(untested, key=lambda a: self.global_visits[a.key])
        caps.authorize(action)
        return action

    def observe(self, before, action, after):
        self.caps.authorize(action)
        if self.actions >= MAX_ACTIONS:
            raise RuntimeError("Visual exploration action budget exceeded")
        state = self.state(before, remember=True)
        next_state = self.state(after, remember=True)
        if self.hints is not None and self.hints.propose(before) == action:
            self.hint_actions += 1
        self.visits[state, action.key] += 1
        self.global_visits[action.key] += 1
        self.states.update((state, next_state))
        self.recent.append(state)
        self.actions += 1
        changed, coarse = before.digest != after.digest, state != next_state
        self.changed += int(changed)
        self.coarse_changed += int(coarse)
        self.stagnant = 0 if coarse else self.stagnant + 1
        if coarse:
            self.unchanged_holds=0
        elif isinstance(action,ExtendedAction) and action.kind=="hold":
            self.unchanged_holds+=1
        return dict(frame_changed=changed, coarse_state_changed=coarse,
                    state=state, next_state=next_state, native_evidence=False,
                    reward_inferred=False, causal=False)

    def report(self):
        return dict(actions=self.actions, observed_states=len(self.states),
                    unique_state_actions=len(self.visits), unique_actions=len(self.global_visits),
                    frame_changes=self.changed, coarse_state_changes=self.coarse_changed,
                    stop_reason=self.reason, native_authority=False, promotion=False,
                    automatic_restart=False,
                    **({"policy":"adaptive-native-v2","state_representation":"native-pooled-v1","stagnation_limit":self.stagnation_limit,
                        "consecutive_unchanged":self.stagnant,"unchanged_holds":self.unchanged_holds,"authorized_taps":len(self.caps.keys),
                        "holds_authorized":"hold" in self.caps.extended} if self.adaptive else {}),
                    **({"operator_hint_matches":self.hint_actions,"operator_artifact":self.hints.ident}
                       if self.hints is not None else {}))
