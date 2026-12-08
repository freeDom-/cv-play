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
        self.previous = None

    def decide(self, obs, allowed_keys, history, goal):
        signature = obs.pixels(PROBES)
        if self.previous and history:
            old_signature, old_key, old_digest = self.previous
            last = history[-1]
            if last["before"] == old_digest and last["key"] == old_key and last["reward"] is not None:
                self.attempts.setdefault(old_signature, {})[old_key] = last["reward"]
        outcomes = self.attempts.setdefault(signature, {})
        positive = [key for key in allowed_keys if outcomes.get(key, 0) > 0]
        unseen = [key for key in allowed_keys if key not in outcomes]
        key = (positive or unseen or list(allowed_keys))[0]
        self.previous = (signature, key, obs.digest)
        # Propose reusable tools only after observing success for this visual cue.
        skill = None
        if key in positive and len(self.attempts) > 1:
            for i, (x, y) in enumerate(PROBES):
                if all(other == signature or other[i] != signature[i] for other in self.attempts):
                    skill = Skill(x, y, signature[i], 0, Action(key))
                    break
        return Decision(Action(key), f"Key {key} may advance the current visual state", skill)
