from PIL import Image, ImageDraw

from cvplay.actions import ActionCapabilities
from cvplay.core import Action, Observation
from cvplay.native_visual_state import NativeVisualStates, MAX_REFERENCES
from cvplay.novelty import fingerprint
from cvplay.visual_exploration import VisualExplorer


def frame(x=400, y=300, noise=False):
    # Small player in a browser-sized static frame, away from legacy sample points.
    image = Image.new("RGB", (960, 720), (35, 29, 42))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 959, 60), fill=(120, 120, 120))
    draw.rectangle((x, y, x + 34, y + 34), fill=(245, 245, 245))
    if noise:
        draw.rectangle((20, 100, 23, 103), fill=(245, 245, 245))
    return Observation.from_image(image)


def test_native_localized_movement_is_not_stagnation():
    caps = ActionCapabilities(("w", "a", "s", "d", "space"))
    explorer = VisualExplorer(caps, adaptive=True)
    explorer.start()
    frames = [frame(), frame(y=260), frame(x=360, y=260), frame(x=360), frame()]
    # All four positions are outside the sparse legacy point samples.
    assert len({fingerprint(obs) for obs in frames}) == 1
    for key, before, after in zip(caps.keys, frames, frames[1:]):
        assert explorer.observe(before, Action(key), after)["coarse_state_changed"]
    report = explorer.report()
    assert report["observed_states"] == 4
    assert report["coarse_state_changes"] == 4
    assert report["consecutive_unchanged"] == 0
    assert not explorer.observe(frames[-1], Action("space"), frames[-1])["coarse_state_changed"]
    assert explorer.report()["consecutive_unchanged"] == 1


def test_small_noise_matches_fixed_representative():
    states = NativeVisualStates()
    initial = states.identify(frame(), remember=True)
    assert states.identify(frame(noise=True), remember=True) == initial
    assert len(states.references) == 1
    assert states.identify(frame(x=360)) != initial
    assert len(states.references) == 1  # Unexecuted proposals do not create state.


def test_native_reference_memory_is_bounded():
    states = NativeVisualStates()
    for i in range(MAX_REFERENCES + 3):
        image = Image.new("RGB", (160, 120), (i % 3 * 80, 0, 0))
        ImageDraw.Draw(image).rectangle((i, 30, i + 10, 70), fill="white")
        states.identify(Observation.from_image(image), remember=True)
    assert len(states.references) == MAX_REFERENCES
