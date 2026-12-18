"""Small scheduler-relative host-call brackets, not timestamps of game events."""
from math import isfinite


CLOCK = "scheduler_monotonic_relative_us_v1"
CALLS = ("recapture", "dispatch", "post_capture")
MAX_US = 120_000_000


def validate_brackets(value):
    """Validate a complete bounded row before exposing any of its timing."""
    if type(value) is not dict or set(value) != set(CALLS):
        raise ValueError("Invalid host-call timing")
    last = -1
    for name in CALLS:
        pair = value[name]
        if (type(pair) is not list or len(pair) != 2 or
                any(type(v) is not int or not 0 <= v <= MAX_US for v in pair) or
                not last <= pair[0] <= pair[1]):
            raise ValueError("Invalid host-call timing")
        last = pair[1]
    return value


def brackets(intervals, anchor, deadline):
    """Omit, not approximate, incomplete, regressing or late measurements."""
    if set(intervals) != set(CALLS):
        return None
    stamps = [stamp for name in CALLS for stamp in intervals[name]]
    if any(not isfinite(stamp) for stamp in stamps):
        return None
    if stamps[0] < anchor or stamps[-1] > deadline or any(a > b for a, b in zip(stamps, stamps[1:])):
        return None
    # Quantize every sample with the same rule, preserving order at the
    # advertised microsecond resolution. Equal endpoints are permitted.
    try:
        return validate_brackets({
            name: [int((stamp-anchor)*1_000_000) for stamp in intervals[name]]
            for name in CALLS
        })
    except (ValueError, OverflowError):
        return None
