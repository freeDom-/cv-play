"""Check only visual semantics; hosted CI is not a wall-clock benchmark."""
from pathlib import Path

import pytest

from cvplay.reactive import load_catalog, propose
from cvplay.realtime_game import RealtimeHurdles

CATALOG = Path(__file__).resolve().parents[1] / "examples/reactive-hurdles-cue.json"


@pytest.mark.parametrize(("seed", "key"), [(0, "a"), (1, "s"), (2, "d")])
def test_catalog_requires_visible_cue_and_hurdle(seed, key):
    now = 0.0
    env = RealtimeHurdles(clock=lambda: now)
    env.reset(seed)
    skills = load_catalog(CATALOG)
    assert propose(env.observe(), skills, env.action_capabilities) is None
    action = None
    # Probe screenshots through an artificial clock on development only;
    # never inspect the adapter's private key or timing state.
    for tick in range(1, 21):
        now = tick * 0.04
        obs = env.observe()
        action = propose(obs, skills, env.action_capabilities)
        if obs.pixel(70 / 239, 105 / 159) == (220, 40, 40):
            break
        assert action is None
    assert action is not None and action.key == key
    assert env.act(action).reward == 1
