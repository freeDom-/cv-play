"""Reparse only the raw recordings already pinned by a checked route."""
from contextlib import contextmanager
import os

from .discovery_clip import _absolute_clip_path, _pinned_directory, _regular_member
from .discovery_evidence import _read_open_recording
from .storage import canonical
from .temporal import FRAME, ID

# Aggregate work caps, not per source. Repeated references cost work even
# when the existing parser caches a previously decoded PNG.
MAX_RAW_BYTES = 64 * 1024 * 1024
MAX_RAW_PIXELS = 48 * 1024 * 1024
MAX_RAW_EVENTS = 8192
MAX_RAW_REFS = 4096
MAX_RAW_SESSIONS = 17


class _Budget:
    def __init__(self):
        self.bytes = MAX_RAW_BYTES
        self.pixels = MAX_RAW_PIXELS
        self.events = MAX_RAW_EVENTS
        self.refs = MAX_RAW_REFS

    def _charge(self, field, amount):
        left = getattr(self, field) - amount
        if left < 0:
            raise ValueError("Raw route recording exceeds aggregate verification budget")
        setattr(self, field, left)

    def charge_pixels(self, count):
        self._charge("pixels", count)

    def charge_ref(self):
        self._charge("refs", 1)

    def charge_event(self):
        self._charge("events", 1)


class _BoundedStream:
    def __init__(self, stream, budget):
        self.stream, self.budget = stream, budget

    def _read(self, method, count):
        data = method(min(count, self.budget.bytes + 1))
        self.budget._charge("bytes", len(data))
        return data

    def read(self, count):
        return self._read(self.stream.read, count)

    def readline(self, count):
        return self._read(self.stream.readline, count)


@contextmanager
def _opened_child(parent_fd, name):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(name, flags, dir_fd=parent_fd)
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def pinned_recordings_root(root):
    # Independently anchor the explicitly selected raw tree. It is not the
    # SQLite profile selector, nor is this a filesystem snapshot.
    with _pinned_directory(_absolute_clip_path(root)) as fd:
        yield fd


def read_pinned_recording(sessions_fd, session, game, budget, *, on_frame_png=None):
    """Use one aggregate budget and never reopen the raw tree by pathname."""
    if type(session) is not str or not ID.fullmatch(session):
        raise ValueError("Invalid pinned raw recording identifier")
    with _opened_child(sessions_fd, session) as session_fd:
        @contextmanager
        def open_member(name):
            if name != "events.jsonl" and not FRAME.fullmatch(name):
                raise ValueError("Invalid pinned raw recording member")
            with _regular_member(session_fd, name) as stream:
                yield _BoundedStream(stream, budget)

        with open_member("events.jsonl") as log:
            observed, _ = _read_open_recording(log, open_member, game, budget=budget, on_frame_png=on_frame_png)
    return observed


def check_pinned_recordings(sessions_fd, checked, trial):
    sources = [*checked.sources, (trial, checked.original_trial)]
    if not 1 <= len(sources) <= MAX_RAW_SESSIONS:
        raise ValueError("Invalid pinned raw recording count")
    budget = _Budget()
    for session, expected in sources:
        observed = read_pinned_recording(sessions_fd, session, expected["scope"]["game"], budget)
        if canonical(observed) != canonical(expected):
            raise ValueError("Raw route recording differs from pinned discovery evidence")
    return len(sources)
