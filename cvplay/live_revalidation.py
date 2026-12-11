"""Conservative revalidation of delayed, explicitly authorized menu clicks.

This is a visual heuristic, not evidence of semantic state equality. Default
playback remains exact. Never relax keyboard, drag, scroll or movement checks.
"""
from io import BytesIO
from PIL import Image,ImageChops
from .actions import ExtendedAction


def match_observation(original,current,action,*,guarded=False):
    if original.geometry!=current.geometry:
        return None
    if original.digest==current.digest:
        return "exact"
    if (not guarded or not isinstance(action,ExtendedAction) or action.kind!="click"
            or action.button!="left" or action.point is None
            or not all(.15<=v<=.85 for v in action.point)):
        return None
    with Image.open(BytesIO(original.png)) as a, Image.open(BytesIO(current.png)) as b:
        if a.size!=b.size or min(a.size)<80 or a.mode!="RGB" or b.mode!="RGB":
            return None
        w,h=a.size
        if w>1280 or h>960:
            return None
        diff=ImageChops.difference(a,b)
        r,g,blue=diff.split()
        mask=ImageChops.lighter(ImageChops.lighter(r,g),blue)
        # Exact central 90% on each axis (including the full click neighborhood).
        mx,my=max(1,w//20),max(1,h//20)
        if mask.crop((mx,my,w-mx,h-my)).getbbox():
            return None
        changed=w*h-mask.histogram()[0]
        if changed>max(1,w*h//200):  # <= 0.5% changed pixels, regardless of amplitude
            return None
        return "guarded_edge_drift"
