"""Conservative revalidation of delayed, explicitly authorized menu clicks.

This is a visual heuristic, not evidence of semantic state equality. Default
playback remains exact. Never relax keyboard, drag, scroll or movement checks.
"""
from io import BytesIO
from PIL import Image,ImageChops
from .actions import ExtendedAction
from .capture_region import validate_region, region_geometry


MAX_REQUEST_TIMEOUT = 25  # seconds, plus 2 for transport and 2 for scheduling


def turn_bounds(region):
    bounds = validate_region(region)
    if bounds is None or bounds[2]-bounds[0] > .30 or bounds[3]-bounds[1] > .20:
        raise ValueError("Invalid turn control bounds")
    return bounds


def turn_indicator(obs, bounds):
    """Compare only the approved control, never a busy game's whole frame."""
    from hashlib import sha256
    with Image.open(BytesIO(obs.png)) as im:
        box = region_geometry((0,0,*im.size), bounds)
        return sha256(im.crop(box).tobytes()).digest()


def _turn_frame(obs, cache):
    if obs.png not in cache:
        with Image.open(BytesIO(obs.png)) as im:
            if im.mode != "RGB" or min(im.size)<80 or im.width>1280 or im.height>960:
                return None
            cache[obs.png] = im.copy()
    return cache[obs.png]


def _match_turn(original, current, action, bounds, cache):
    if not isinstance(action, ExtendedAction) or action.kind != "click" or action.button != "left":
        return None
    left, top, right, bottom = turn_bounds(bounds)
    if not action.point or not (left < action.point[0] < right and top < action.point[1] < bottom):
        return None
    if original.digest == current.digest:
        return "exact"
    a, b = _turn_frame(original,cache), _turn_frame(current,cache)
    if a is None or b is None or a.size != b.size:
        return None
    w,h = a.size
    diff = ImageChops.difference(a,b)
    # Require a stable margin around the entire approved control too.
    x1,y1,x2,y2 = region_geometry((0,0,w,h), bounds)
    pad = max(2,min(w,h)//160)
    if diff.crop((max(0,x1-pad),max(0,y1-pad),min(w,x2+pad),min(h,y2+pad))).getbbox():
        return None
    r,g,blue = diff.split()
    mask = ImageChops.lighter(ImageChops.lighter(r,g),blue)
    if w*h-mask.histogram()[0] <= w*h*.05:
        return "guarded_turn"
    return None


def _panel(image):
    """Find a centered rectangular panel with four continuous contrast edges."""
    w, h = image.size
    gray = image.convert("L")
    edges = []
    for axis, span, length in ((0, h, w), (1, w, h)):
        diff = ImageChops.difference(gray, ImageChops.offset(gray, 1-axis, axis))
        mask = diff.point(lambda v: 255 if v >= 24 else 0)
        if axis == 0:
            mask = mask.transpose(Image.Transpose.TRANSPOSE)
        # Each row now measures contrast across one candidate boundary.
        middle = mask.crop((span*36//100, 0, span*64//100, length))
        scores = middle.resize((1, length), Image.Resampling.BOX)
        candidates = [i for i in range(length//12, length*11//12)
                      if scores.getpixel((0,i)) >= 230
                      and (axis == 1 or mask.crop((0,i,span,i+1)).histogram()[255] < .88*span)]
        if axis == 1:
            left, right, vertical = edges[0]
            # Ignore background dividers extending beyond the vertical sides.
            def corner(y):
                return all(vertical.crop((max(0,y-3),x,min(h,y+4),x+1)).histogram()[255] >= 3
                           for x in (left,right))
            candidates = [i for i in candidates if corner(i)]
        lo = next((i for i in candidates if i <= length*34//100), None)
        hi = next((i for i in reversed(candidates) if i >= length*66//100), None)
        if lo is None or hi is None:
            return None
        edges.append((lo, hi, mask))
    for axis, (lo, hi, mask) in enumerate(edges):
        start, end, _ = edges[1-axis]
        for i in (lo, hi):
            if mask.crop((start,i,end,i+1)).histogram()[255] < .90*(end-start):
                return None
    return edges[0][0], edges[1][0], edges[0][1], edges[1][1]


def _dialog_frame(obs, cache):
    # Per-proposal only. Reuse the two decoded frames when the owner thread
    # compares them both with its final recapture.
    if obs.png not in cache:
        with Image.open(BytesIO(obs.png)) as im:
            if im.mode != "RGB" or min(im.size)<80 or im.width>1280 or im.height>960:
                return None, None
            cache[obs.png] = im.copy(), _panel(im)
    return cache[obs.png]


def match_observation(original,current,action,*,guarded=False,dialog=False,frame_cache=None,turn_region=None):
    if original.geometry!=current.geometry:
        return None
    if turn_region is not None:
        return _match_turn(original,current,action,turn_region,{} if frame_cache is None else frame_cache)
    if original.digest==current.digest:
        return "exact"
    if (not (guarded or dialog) or not isinstance(action,ExtendedAction) or action.kind!="click"
            or action.button!="left" or action.point is None
            or not all(.15<=v<=.85 for v in action.point)):
        return None
    if dialog:
        cache = {} if frame_cache is None else frame_cache
        a, box = _dialog_frame(original, cache)
        b, other = _dialog_frame(current, cache)
        if box is None or box != other or a.size != b.size:
            return None
        w,h = a.size
        r,g,blue = ImageChops.difference(a,b).split()
        mask = ImageChops.lighter(ImageChops.lighter(r,g),blue)
        # Require the entire panel, its boundaries and a margin around
        # the proposed target to be fixed, not just the button itself.
        if w*h-mask.histogram()[0] > w*h*.03:
            return None
        if mask.crop(box).getbbox():
            return None
        left, top, right, bottom = box
        # A flat rectangle alone provides no evidence of a control.
        inner = a.crop((left+2,top+2,right-2,bottom-2))
        if max(hi-lo for lo,hi in inner.getextrema()) < 32:
            return None
        x, y = (round(v*(n-1)) for v,n in zip(action.point,(w,h)))
        pad = max(8, min(w,h)//32)
        if left+pad <= x < right-pad and top+pad <= y < bottom-pad:
            return "guarded_dialog"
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
