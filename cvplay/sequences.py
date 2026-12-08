"""Operator-defined, bounded visual action sequences and controller contracts."""
from dataclasses import dataclass
import time

from .actions import capabilities_for
from .core import Skill

MAX_STEPS = 16


@dataclass(frozen=True)
class ControllerCommand:
    """One bounded controller state; no persistent button/axis state."""
    buttons: tuple[str, ...] = ()
    axes: tuple[tuple[str, float], ...] = ()
    duration_ms: int = 25

    def __post_init__(self):
        if (type(self.buttons) is not tuple or len(self.buttons) > 4 or
                any(type(b) is not str or b not in ("a","b","x","y","lb","rb","up","down","left","right","start","back") for b in self.buttons) or
                len(set(self.buttons)) != len(self.buttons) or
                type(self.axes) is not tuple or len(self.axes) > 4 or
                type(self.duration_ms) is not int or not 25 <= self.duration_ms <= 1000):
            raise ValueError("Invalid controller command")
        names = []
        for pair in self.axes:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError("Invalid controller axis")
            name, value = pair
            if (type(name) is not str or name not in ("lx","ly","rx","ry") or type(value) not in (int,float)
                    or not -1 <= value <= 1 or name in names):
                raise ValueError("Invalid controller axis")
            names.append(name)
        if not self.buttons and not self.axes:
            raise ValueError("Empty controller command")


@dataclass(frozen=True)
class ControllerScope:
    buttons: tuple[str, ...]
    axes: tuple[str, ...]

    def __post_init__(self):
        if (type(self.buttons) is not tuple or type(self.axes) is not tuple or
                any(type(b) is not str or b not in ("a","b","x","y","lb","rb","up","down","left","right","start","back") for b in self.buttons) or
                any(type(a) is not str or a not in ("lx","ly","rx","ry") for a in self.axes) or
                len(set(self.buttons)) != len(self.buttons) or len(set(self.axes)) != len(self.axes)):
            raise ValueError("Invalid controller scope")

    def authorize(self, command):
        if type(command) is not ControllerCommand:
            raise ValueError("Invalid controller command")
        if any(b not in self.buttons for b in command.buttons) or any(a not in self.axes for a,_ in command.axes):
            raise ValueError("Controller command outside scope")


def controller_pulse(driver, scope, command, *, guard, cancelled=lambda:False, clock=time.monotonic, sleep=time.sleep):
    """Trusted, owner-thread driver interface; no platform driver bundled.

    guard must revalidate operator authorization/focus. Always attempt neutral
    after a state injection, including partially failed driver calls.
    """
    if type(scope) is not ControllerScope or not callable(guard) or not callable(cancelled):
        raise ValueError("Invalid controller scope")
    scope.authorize(command)
    if cancelled():
        return False
    guard()
    if cancelled():
        return False
    try:
        deadline = clock()+command.duration_ms/1000
        driver.set_state(command.buttons, dict(command.axes))
        while True:
            if cancelled():
                return False
            guard()
            remaining = deadline-clock()
            if remaining <= 0:
                return True
            sleep(min(.02,remaining))
    finally:
        driver.neutral()


def run_sequence(env, skills, *, seconds=10, max_age_ms=100, cancelled=lambda:False):
    """Execute at most sixteen operator-supplied visual steps on the owner thread.

    Each step must match twice on unchanged fresh observations. No blind action
    queue, controller injection or automatic reward promotion. Closes the env.
    """
    try:
        if (type(skills) not in (tuple,list) or not 1 <= len(skills) <= MAX_STEPS or
                type(seconds) not in (int,float) or not .1 <= seconds <= 30 or
                type(max_age_ms) is not int or not 10 <= max_age_ms <= 1000 or
                not callable(cancelled)):
            raise ValueError("Invalid sequence limits")
        caps = capabilities_for(env)
        frozen = tuple(Skill.parse(s.to_dict()) for s in skills)
        from .relative import RelativeSkill
        if any(isinstance(s,RelativeSkill) for s in frozen):
            raise ValueError("Sequence requires fixed visual predicates")
        for skill in frozen:
            caps.authorize(skill.action)
        deadline = time.monotonic()+seconds
        completed = 0
        terminal = False
        reward = 0.
        known = False
        reason = "complete"
        def fresh(obs):
            return 0 <= time.monotonic()-obs.captured_at <= max_age_ms/1000
        for skill in frozen:
            if cancelled() or time.monotonic() >= deadline:
                reason = "cancelled or deadline"
                break
            before = env.observe()
            if not fresh(before) or not skill.matches(before):
                reason = "precondition"
                break
            check = env.observe()
            if (before.digest != check.digest or before.geometry != check.geometry or
                    not fresh(before) or not fresh(check)):
                reason = "changed or stale"
                break
            if capabilities_for(env) != caps:
                raise RuntimeError("Sequence scope changed")
            caps.authorize(skill.action)
            if cancelled() or time.monotonic() >= deadline or not fresh(before) or not fresh(check):
                reason = "cancelled or stale"
                break
            outcome = env.act(skill.action)
            completed += 1
            if outcome.reward is not None:
                known = True
                reward += outcome.reward
            terminal = outcome.terminal
            if terminal:
                reason = "terminal"
                break
        return dict(completed=completed, terminal=terminal, reward=reward if known else None,
                    stop=reason, promotion=False)
    finally:
        env.close()
