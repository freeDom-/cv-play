"""Conservative native capture diagnostics; not a game-state classifier."""
from collections import Counter

from PIL import Image


def capture_quality(image):
    """Bound analysis cost and distinguish suspect blankness from static content.

    A uniform or nearly uniform capture can be a legitimate game state. It is
    still unsuitable for unattended input decisions; preview remains available.
    """
    if not isinstance(image,Image.Image) or min(image.size)<2:
        raise ValueError("Invalid capture image")
    sample=image.convert("RGB")
    sample.thumbnail((96,96),Image.Resampling.NEAREST)
    counts=Counter(sample.get_flattened_data() if hasattr(sample, 'get_flattened_data') else sample.getdata())
    total=sample.width*sample.height
    dominant,count=counts.most_common(1)[0]
    fraction=count/total
    near=sum(n for color,n in counts.items() if max(abs(a-b) for a,b in zip(color,dominant))<=4)/total
    extrema=sample.getextrema()
    contrast=max(hi-lo for lo,hi in extrema)
    reason=("uniform" if len(counts)==1 else "near_uniform" if near>=.985 else
            "low_contrast" if contrast<=6 else None)
    return dict(width=image.width,height=image.height,dominant_fraction=round(fraction,5),
                near_dominant_fraction=round(near,5),channel_range=contrast,
                sample_pixels=total,suspect=reason is not None,reason=reason)
