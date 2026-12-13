"""Approximate native exploration states, never action-dispatch authority."""
from hashlib import sha256
from io import BytesIO

from PIL import Image, ImageChops

SAMPLE_SIZE = (160, 120)
CHANNEL_DELTA = 24
MIN_CHANGED_CELLS = 8
MAX_REFERENCES = 65


def sample(obs):
    with Image.open(BytesIO(obs.png)) as image:
        if image.width > 1280 or image.height > 960:
            raise ValueError("Native visual state frame exceeds bounds")
        return image.size, image.convert("RGB").resize(SAMPLE_SIZE, Image.Resampling.BOX)


def changed_cells(a, b):
    """Count pooled RGB cells with at least one substantially changed channel."""
    r, g, blue = ImageChops.difference(a, b).split()
    mask = ImageChops.lighter(ImageChops.lighter(r, g), blue)
    return sum(mask.histogram()[CHANNEL_DELTA:])


class NativeVisualStates:
    """Compare with fixed representatives, not a drifting moving average.

    Proposal-only frames do not consume memory. Representatives are committed
    on observed actions, and the bounded FIFO is independent of skill storage.
    Neither approximate matching nor exact state IDs imply causal reward.
    """
    def __init__(self):
        self.references = {}
        self.cached = None

    def identify(self, obs, *, remember=False):
        digest = obs.digest
        if self.cached is not None and self.cached[0] == digest:
            size, image = self.cached[1:]
        else:
            size, image = sample(obs)
            self.cached = (digest, size, image)
        best = None
        distance = MIN_CHANGED_CELLS
        for state, (old_size, old) in self.references.items():
            if old_size != size:
                continue
            count = changed_cells(image, old)
            if count < distance:
                best, distance = state, count
                if count == 0:
                    break
        if best is not None:
            return best
        state = sha256(f"native-pooled-v1:{size}:".encode() + image.tobytes()).hexdigest()
        if remember:
            if len(self.references) >= MAX_REFERENCES:
                self.references.pop(next(iter(self.references)))
            self.references[state] = (size, image)
        return state
