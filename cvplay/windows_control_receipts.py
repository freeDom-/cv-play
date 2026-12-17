"""Receipt tracking for the existing owner-thread Windows SendInput broker."""
from contextlib import contextmanager
import time

from .paired_control_sampling import ObservationGate, ReleaseReceipt


_MOUSE_BUTTON_EVENT = {
    0x02: ("left", False), 0x04: ("left", True),
    0x08: ("right", False), 0x10: ("right", True),
    0x20: ("middle", False), 0x40: ("middle", True),
}


class WindowsControlReceipts:
    """Track only SendInput events the existing broker acknowledged.

    Nothing here can send input. Idle means no tracked broker attempt is
    in flight and the native guard sees no relevant held input now. It does
    not attest what the game processed or exclude out-of-band operator input.
    """

    def __init__(self, scope, owner_check, native_guard):
        self.scope = scope
        self._owner_check, self._native_guard = owner_check, native_guard
        self._clock = time.monotonic
        self._generation = 0
        self._busy = False
        self._invalid = False
        self._held = set()
        self._released_at = None
        self._receipt = None

    def _invalidate(self):
        self._invalid = True
        self._receipt = None

    def gate(self):
        self._owner_check()
        if not self._busy and not self._invalid:
            try:
                self._native_guard()
            except (OSError, RuntimeError, ValueError):
                self._invalidate()
        return ObservationGate(self.scope, self._generation,
                               idle=not (self._busy or self._invalid), stopped=self._invalid)

    def take_release_receipt(self):
        """Return at most one still-current, locally acknowledged release."""
        state = self.gate()
        receipt, self._receipt = self._receipt, None
        return receipt if state.idle else None

    @contextmanager
    def track(self, action):
        self._owner_check()
        if self._busy:
            self._invalidate()
            raise RuntimeError("Nested control dispatch has no usable receipt")
        self._generation += 1
        self._receipt = None
        self._held.clear()
        self._released_at = None
        if self._invalid:
            raise RuntimeError("Paired control sampling scope is stopped")
        try:
            self._native_guard()
        except (OSError, RuntimeError, ValueError):
            self._invalidate()
            raise
        self._busy = True
        started = self._clock()
        try:
            yield
        except BaseException:
            self._invalidate()
            raise
        else:
            if self._held:
                self._invalidate()
            if not self._invalid and self._released_at is not None and started <= self._released_at:
                self._receipt = ReleaseReceipt(self.scope, self._generation, action,
                                               started, self._released_at)
        finally:
            self._busy = False

    def accepted_event(self, event):
        """Called only after SendInput returns one accepted event."""
        stamp = self._clock()
        if not self._busy:
            self._invalidate()
            return
        if event.type == 1:  # Keyboard, possibly an extended virtual key.
            token, released = ("key", event.ki.wVk), bool(event.ki.dwFlags & 0x02)
        elif event.type == 0:
            flags = event.mi.dwFlags
            if flags == 0x0800:  # Wheel has no acknowledged up event.
                return
            transition = _MOUSE_BUTTON_EVENT.get(flags)
            if transition is None:
                self._invalidate()
                return
            button, released = transition
            token = ("button", button)
        else:
            self._invalidate()
            return
        if released:
            if token not in self._held:
                self._invalidate()
                return
            self._held.remove(token)
            self._released_at = stamp
        else:
            if token in self._held:
                self._invalidate()
                return
            self._held.add(token)
