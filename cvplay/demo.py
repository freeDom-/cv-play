"""Deterministic visual reference environment, separate from the core."""
from PIL import Image, ImageDraw
from .core import Action, Decision, Observation, Outcome, Skill


class DemoGame:
    allowed_keys = ("a", "s", "d")
    colors = ((220, 40, 40), (40, 180, 60), (40, 80, 220))
    _controls = ("s", "d", "a")

    def __init__(self):
        self.reset(0)

    def reset(self, seed):
        self.stage = seed % 3
        self.completed = 0

    def observe(self):
        image = Image.new("RGB", (320, 240), self.colors[self.stage])
        ImageDraw.Draw(image).text((12, 12), f"Progress: {self.completed}/3", fill="white")
        return Observation.from_image(image)

    def act(self, action):
        if action.key not in self.allowed_keys:
            raise ValueError("Unauthorized key")
        if action.key != self._controls[self.stage]:
            return Outcome(-1, False)
        self.completed += 1
        self.stage = (self.stage + 1) % 3
        return Outcome(1, self.completed == 3)

    def close(self):
        pass


PROBES = ((.5, .5),) + tuple((x, y) for y in (.25, .5, .75) for x in (.25, .5, .75) if (x, y) != (.5, .5))


class ExplorationModel:
    """Offline reference policy; sees only pixels, allowed keys and reward evidence.

    It is not an LLM and does not access the game's control mapping.
    """
    def __init__(self):
        self.attempts = {}

    def decide(self, obs, allowed_keys, history, goal):
        signature = obs.pixels(PROBES)
        outcomes = self.attempts.setdefault(signature, {})
        positive = [key for key in allowed_keys if outcomes.get(key, 0) > 0]
        unseen = [key for key in allowed_keys if key not in outcomes]
        key = (positive or unseen or list(allowed_keys))[0]
        # Propose reusable tools only after observing success for this visual cue.
        skill = None
        if key in positive and len(self.attempts) > 1:
            for i, (x, y) in enumerate(PROBES):
                if all(other == signature or other[i] != signature[i] for other in self.attempts):
                    skill = Skill(x, y, signature[i], 0, Action(key))
                    break
            if skill is None:
                parts = tuple(Skill(x, y, rgb, 0, Action(key)) for (x,y),rgb in zip(PROBES,signature))
                first = parts[0]
                skill = Skill(first.x, first.y, first.rgb, first.tolerance, first.action, parts[1:])
        return Decision(Action(key), f"Key {key} may advance the current visual state", skill)

    def observe_outcome(self, obs, action, outcome, reward_source):
        """Consume only directly observed native feedback, including final actions."""
        if reward_source == "native" and outcome.reward is not None:
            self.attempts.setdefault(obs.pixels(PROBES), {})[action.key] = outcome.reward


class ActionExplorationModel(ExplorationModel):
    """Finite reference exploration over generic authorized action samples.

    No game-specific mapping; this is not a continuous-action optimizer.
    """
    @staticmethod
    def proposals(caps):
        from itertools import combinations
        from .actions import ExtendedAction
        result = [Action(key) for key in caps.keys]
        def add(kind, **fields):
            if kind in caps.extended:
                result.append(ExtendedAction.parse(dict(kind=kind, **fields)))
        points = ((.25, .25), (.5, .5), (.75, .75), (.25, .75), (.75, .25))
        for key in caps.keys:
            for duration in (250, 500):
                add("hold", keys=[key], duration_ms=duration)
        if "chord" in caps.extended:
            for keys in list(combinations(caps.keys, 2))[:16]:
                add("chord", keys=keys, duration_ms=250)
        for point in points:
            add("move", point=point)
            for ticks in (-1, 1):
                add("scroll", point=point, ticks=ticks)
            for button in caps.buttons:
                add("click", point=point, button=button)
        for button in caps.buttons:
            for start, end in (((.25,.5),(.75,.5)), ((.75,.5),(.25,.5)),
                               ((.5,.25),(.5,.75)), ((.5,.75),(.5,.25))):
                add("drag", point=start, end=end, button=button, duration_ms=250)
        return result

    def decide_action(self, obs, capabilities, history, goal):
        from .core import ExtendedSkill
        signature = obs.pixels(PROBES)
        outcomes = self.attempts.setdefault(signature, {})
        proposals = self.proposals(capabilities)
        positive = [a for a in proposals if outcomes.get(a.key, 0) > 0]
        unseen = [a for a in proposals if a.key not in outcomes]
        if not (positive or unseen):
            return Decision(None)
        action = (positive or unseen)[0]
        skill = None
        if positive and len(self.attempts) > 1:
            cls = Skill if isinstance(action, Action) else ExtendedSkill
            for i, (x, y) in enumerate(PROBES):
                if all(other == signature or other[i] != signature[i] for other in self.attempts):
                    skill = cls(x, y, signature[i], 0, action)
                    break
            if skill is None:
                parts = tuple(cls(x, y, rgb, 0, action) for (x,y),rgb in zip(PROBES,signature))
                first = parts[0]
                skill = cls(first.x, first.y, first.rgb, first.tolerance, action, parts[1:])
        return Decision(action, "Sampled action may advance the current visual state", skill)

    def observe_action_outcome(self, obs, action, outcome, reward_source):
        self.observe_outcome(obs, action, outcome, reward_source)
