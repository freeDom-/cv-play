"""Receipt tracking for the existing owner-thread Windows SendInput broker."""
from contextlib import contextmanager
import time

from .paired_control_sampling import ObservationGate, ReleaseReceipt
from .win_input import Input


_MOUSE_BUTTON_EVENT = {
    0x02: ("left", False), 0x04: ("left", True),
    0x08: ("right", False), 0x10: ("right", True),
    0x20: ("middle", False), 0x40: ("middle", True),
}


def _event_identity(event):
    if type(event) is Input:
        if event.type == 1:
            key = event.ki
            return ("key", key.wVk, key.wScan, key.dwFlags, key.time, key.dwExtraInfo)
        if event.type == 0:
            mouse = event.mi
            return ("mouse", mouse.dx, mouse.dy, mouse.dwFlags, mouse.mouseData, mouse.time, mouse.dwExtraInfo)
    raise RuntimeError("Unknown Windows input event cannot supply a receipt")


def _transition(identity):
    if identity[0] == "key":
        return ("key", identity[1]), bool(identity[3] & 0x02)
    button = _MOUSE_BUTTON_EVENT.get(identity[3])
    return (("button", button[0]), button[1]) if button is not None else (None, False)


class WindowsControlReceipts:
    """Track only SendInput events the existing broker acknowledged.

    Nothing here can send input. Idle means no tracked broker attempt is
    in flight and the native guard sees no relevant held input now. It does
    not attest what the game processed or exclude out-of-band operator input.
    """

    def __init__(self, scope, owner_check, native_guard, before_new_input=None):
        self.scope = scope
        self._owner_check, self._native_guard = owner_check, native_guard
        self._before_new_input = before_new_input
        self._clock = time.monotonic
        self._generation = 0
        self._busy = False
        self._checking = False
        self._admitting = False
        self._unattempted_press = None
        self._invalid = False
        self._expected = ()
        self._index = 0
        self._pending = None
        self._cleanup = set()
        self._released_at = None
        self._receipt = None

    def _invalidate(self):
        self._invalid = True
        self._receipt = None
        self._pending = None

    def gate(self):
        self._owner_check()
        if self._checking:
            self._invalidate()
        elif not self._busy and not self._invalid:
            self._checking = True
            try:
                self._native_guard()
            except Exception:
                self._invalidate()
            finally:
                self._checking = False
        return ObservationGate(self.scope, self._generation,
                               idle=not (self._busy or self._checking or self._invalid),
                               stopped=self._invalid)

    def take_release_receipt(self):
        """Return at most one still-current, locally acknowledged release."""
        state = self.gate()
        receipt, self._receipt = self._receipt, None
        return receipt if state.idle else None

    @contextmanager
    def track(self, action, expected_events):
        self._owner_check()
        self._generation += 1
        self._receipt = None
        if self._busy or self._checking:
            self._invalidate()
            raise RuntimeError("Nested control dispatch has no usable receipt")
        if self._invalid:
            raise RuntimeError("Paired control sampling scope is stopped")
        self._busy = True  # Before any external callback; it may re-enter.
        self._expected = ()
        self._index = 0
        self._pending = None
        self._cleanup.clear()
        self._unattempted_press = None
        self._released_at = None
        try:
            self._native_guard()
            if self._invalid:
                raise RuntimeError("Paired control sampling scope is stopped")
            self._expected = tuple(_event_identity(event) for event in expected_events())
            started = self._clock()
            if self._invalid:
                raise RuntimeError("Paired control sampling scope is stopped")
            yield
        except BaseException:
            self._invalidate()
            raise
        else:
            if self._pending is not None or self._cleanup or self._index != len(self._expected):
                self._invalidate()
            if not self._invalid and self._released_at is not None and started <= self._released_at:
                self._receipt = ReleaseReceipt(self.scope, self._generation, action,
                                               started, self._released_at)
        finally:
            self._busy = False
            self._expected = ()
            self._pending = None
            self._cleanup.clear()
            self._unattempted_press = None

    def _owned_event(self):
        try:
            self._owner_check()
        except Exception:
            self._invalidate()
            raise
        if not self._busy:
            self._invalidate()
            raise RuntimeError("No matching owner-thread Windows dispatch attempt")

    def _before_send(self, event):
        """Authorize only the expected broker event; no transport exists here."""
        self._owned_event()
        try:
            identity = _event_identity(event)
        except Exception:
            self._invalidate()
            raise
        token, released = _transition(identity)
        if self._admitting:
            self._invalidate()
            raise RuntimeError("Nested Windows event admission")
        if released and token == self._unattempted_press and token is not None and identity in self._expected:
            # The broker records press intent before _send. If admission
            # was refused before transport, no OS release belongs to it.
            self._unattempted_press = None
            return False
        if (self._invalid or self._pending is not None or self._index == len(self._expected)
                or identity != self._expected[self._index]):
            self._invalidate()
            if released and token in self._cleanup and identity in self._expected:
                # The existing broker's finally block must still release an
                # attempted key/button after an interrupted or rejected press.
                self._cleanup.remove(token)
                return None
            raise RuntimeError("Windows input event did not match the authorized receipt sequence")
        if not released and self._before_new_input is not None:
            self._admitting = True
            try:
                self._before_new_input()
                if self._invalid:
                    raise RuntimeError("Paired control sampling scope is stopped")
            except BaseException:
                if token not in self._cleanup:
                    self._unattempted_press = token
                self._invalidate()
                raise
            finally:
                self._admitting = False
        # An owned release must not be prevented by a later deadline/stop.
        ticket = object()
        self._pending = ticket, token, released
        if token is not None and not released:
            self._cleanup.add(token)  # Keep release cleanup even if transport rejects the press.
        return ticket

    def _after_send(self, ticket):
        """Accept only the ticket from this attempt's just-acknowledged SendInput call."""
        self._owned_event()
        if ticket is None and self._invalid:
            return  # Uncounted emergency cleanup cannot supply a receipt.
        if self._pending is None or ticket is not self._pending[0] or self._invalid:
            self._invalidate()
            raise RuntimeError("Windows SendInput acknowledgement has no matching receipt ticket")
        _, key, released = self._pending
        self._pending = None
        self._index += 1
        if released:
            if key not in self._cleanup:
                self._invalidate()
                raise RuntimeError("Windows release acknowledgement did not match a pressed control")
            self._cleanup.remove(key)
            self._released_at = self._clock()

    def _failed_send(self):
        self._owned_event()
        self._invalidate()
