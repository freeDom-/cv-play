"""User-configured, declarative visual objective metrics (no generated code)."""
from dataclasses import dataclass
import json
from pathlib import Path

from .core import Observation, Outcome, Skill


@dataclass(frozen=True)
class VisualObjective:
    """Potential difference across frames; terminal cue is separate from progress.

    This is a user-provided proxy, not independently discovered game truth.
    """
    progress: tuple[Skill, ...]
    terminal: Skill

    @classmethod
    def load(cls, path: Path):
        if path.stat().st_size > 65536:
            raise ValueError("Objective file too large")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or set(raw) != {"progress", "terminal"}:
            raise ValueError("Invalid objective fields")
        def cue(value):
            if not isinstance(value, dict) or set(value) != {"x", "y", "rgb", "tolerance"}:
                raise ValueError("Invalid objective cue")
            return Skill.parse({**value, "key": "a"})
        if not isinstance(raw["progress"], list) or not 1 <= len(raw["progress"]) <= 32:
            raise ValueError("Expected 1–32 progress cues")
        progress = tuple(cue(item) for item in raw["progress"])
        if len(set(progress)) != len(progress):
            raise ValueError("Duplicate progress cues")
        return cls(progress, cue(raw["terminal"]))

    def describe(self):
        def cue(skill):
            return {k: v for k, v in skill.to_dict().items() if k != "key"}
        return {"progress": [cue(s) for s in self.progress], "terminal": cue(self.terminal)}

    def initial_terminal(self, obs: Observation) -> bool:
        return self.terminal.matches(obs)

    def assess(self, before: Observation, after: Observation, native: Outcome) -> Outcome:
        if native.reward is not None or native.terminal:
            return native
        delta = sum(s.matches(after) for s in self.progress) - sum(s.matches(before) for s in self.progress)
        return Outcome(float(delta), self.terminal.matches(after))
