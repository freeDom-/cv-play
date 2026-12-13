"""Explicit client-relative crop contract for native supervised sessions."""
import math


def validate_region(region):
    if region is None:
        return None
    if (type(region) not in (tuple,list) or len(region)!=4 or
            any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in region)):
        raise ValueError("Invalid capture region; expected x1,y1,x2,y2 between 0 and 1")
    x1,y1,x2,y2=region
    if x2-x1<.05 or y2-y1<.05:
        raise ValueError("Capture region must cover at least 5% of each client axis")
    return tuple(float(v) for v in region)


def parse_region(value):
    if value is None:
        return None
    try:
        return validate_region(tuple(float(v) for v in value.split(",")))
    except (ValueError,TypeError,AttributeError):
        raise ValueError("Invalid capture region; expected x1,y1,x2,y2 between 0 and 1") from None


def region_geometry(geometry,region):
    """Pixel-exclusive desktop rectangle; cannot extend beyond the client."""
    if region is None:
        return geometry
    x,y,right,bottom=geometry
    w,h=right-x,bottom-y
    x1,y1,x2,y2=validate_region(region)
    cropped=(x+math.floor(w*x1),y+math.floor(h*y1),
             min(right,x+math.ceil(w*x2)),min(bottom,y+math.ceil(h*y2)))
    if cropped[2]-cropped[0]<2 or cropped[3]-cropped[1]<2:
        raise ValueError("Capture region is too small for the current client")
    return cropped


def region_point(geometry,point):
    x,y,right,bottom=geometry
    if (len(point)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in point)):
        raise ValueError("Pointer coordinates outside capture region")
    return x+round(point[0]*(right-x-1)),y+round(point[1]*(bottom-y-1))
