"""Experimental Windows foreground-window capture and bounded input."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
import threading
import time
from dataclasses import replace
from hashlib import sha256
from PIL import ImageGrab, __version__ as pillow_version
from .core import Action, Observation, Outcome
from .actions import ActionCapabilities
from .integration import stop_requested
from .capture_quality import capture_quality
from .capture_region import validate_region, region_geometry, region_point
from . import win_input
from .storage import canonical

SPECIAL = {"up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27, "space": 0x20,
           "enter": 0x0D, "escape": 0x1B, "tab": 0x09, **{f"f{i}": 0x6F+i for i in range(1, 13)}}
_BUTTON_EVENTS = {"left": (2, 4), "right": (8, 16), "middle": (32, 64)}


def _key_codes(keys):
    return [(SPECIAL[k] if k in SPECIAL else ord(k.upper()), int(k in ("up", "down", "left", "right"))) for k in keys]


class WindowsGame:
    def __init__(self, hwnd: int, allowed_keys: tuple[str, ...], *, extended=(), buttons=(), stop_file=None, external_stop=None, expected_identity=None, capture_only=False, capture_region=None, fast_png=False):
        if sys.platform != "win32":
            raise RuntimeError("Native Windows Python is required")
        if (not allowed_keys and not extended) or "f12" in allowed_keys:
            raise ValueError("Explicit key allowlist required; F12 is reserved for stop")
        for key in allowed_keys:
            Action(key)
        self.action_capabilities = ActionCapabilities(allowed_keys, tuple(extended), tuple(buttons))
        self.hwnd, self.allowed_keys = hwnd, allowed_keys
        self._pointer = any(k in extended for k in ("move", "click", "scroll", "drag"))
        if type(capture_only) is not bool:
            raise ValueError("Invalid capture-only option")
        self._capture_only = capture_only
        self._fast_png = fast_png
        self._capture_region = validate_region(capture_region)
        self._observed_region = None
        self._capture_diagnostics = None
        self._dispatch_diagnostics = None
        self._geometry = None
        self._observed_at = None
        self._dpi_previous = None
        self._owner_thread = threading.get_ident()
        self.user = ctypes.WinDLL("user32", use_last_error=True)
        self.user.GetForegroundWindow.restype = wintypes.HWND
        self.user.IsWindow.argtypes = [wintypes.HWND]
        self.user.IsWindowVisible.argtypes = [wintypes.HWND]
        self.user.IsIconic.argtypes = [wintypes.HWND]
        self.user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self.user.GetWindowThreadProcessId.restype = wintypes.DWORD
        self.user.GetAsyncKeyState.argtypes = [ctypes.c_int]
        self.user.GetAsyncKeyState.restype = ctypes.c_short
        win_input.configure(self.user)
        self._stop_file = stop_file
        self._external_stop = external_stop
        if stop_requested(stop_file) or (external_stop is not None and external_stop.is_set()):
            raise InterruptedError("External stop requested")
        self._stopped = threading.Event()
        self._closed = threading.Event()
        self._watcher = None
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        self.kernel.CreateMutexW.restype = wintypes.HANDLE
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self._lease = self.kernel.CreateMutexW(None, False, "Local\\cv-play-input-v1")
        error = ctypes.get_last_error()
        if not self._lease:
            raise ctypes.WinError(error)
        if error == 183:  # ERROR_ALREADY_EXISTS: another session owns the named handle.
            self.kernel.CloseHandle(self._lease)
            self._lease = None
            raise RuntimeError("Another cv-play input session is active")
        try:
            self._window_identity = self._identity()
            if expected_identity is not None and self._window_identity != expected_identity:
                raise RuntimeError("Authorized window identity changed")
            self._init_capture_geometry()
            if self._pointer:
                self._init_pointer()
            self._check()
            self._watcher = threading.Thread(target=self._watch_stop, daemon=True)
            self._watcher.start()
        except BaseException:
            self.close()
            raise

    def _watch_stop(self):
        try:
            while not self._closed.wait(.02):
                if self._external_cancelled() or stop_requested(getattr(self, "_stop_file", None)) or self.user.GetAsyncKeyState(0x7B) & 0x8000:
                    self._stopped.set()
                    return
        except Exception:
            self._stopped.set()  # Fail closed if polling fails.

    def _external_cancelled(self):
        event=getattr(self,"_external_stop",None)
        return event is not None and event.is_set()

    def _identity(self):
        pid = wintypes.DWORD()
        tid = self.user.GetWindowThreadProcessId(self.hwnd, ctypes.byref(pid))
        if not tid or not pid.value:
            raise RuntimeError("Cannot identify authorized game window")
        return tid, pid.value

    def _require_owner(self):
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError("Input session must remain on its owner thread")

    def _check(self):
        if self._closed.is_set() or self._stopped.is_set():
            raise InterruptedError("Input session stopped")
        self._require_owner()
        if self._external_cancelled() or stop_requested(getattr(self, "_stop_file", None)):
            self._stopped.set()
            raise InterruptedError("External stop requested")
        if self.user.GetAsyncKeyState(0x7B) & 0x8000:
            self._stopped.set()
            raise InterruptedError("F12 stop requested")
        if not self.user.IsWindow(self.hwnd) or not self.user.IsWindowVisible(self.hwnd) or self.user.IsIconic(self.hwnd) or self.user.GetForegroundWindow() != self.hwnd:
            raise RuntimeError("Authorized game is not the visible foreground window")
        if self._identity() != self._window_identity:
            raise RuntimeError("Authorized window identity changed")
        # Avoid injecting a key combination if the human holds modifiers.
        if any(self.user.GetAsyncKeyState(vk) & 0x8000 for vk in (0x10, 0x11, 0x12, 0x5B, 0x5C)):
            raise RuntimeError("Physical modifier held; stopping")

    def _init_capture_geometry(self):
        user = self.user
        user.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        self._dpi_previous = user.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        if not self._dpi_previous:
            raise RuntimeError("Per-monitor DPI awareness unavailable")
        user.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        user.GetSystemMetrics.argtypes = [ctypes.c_int]
        user.WindowFromPoint.argtypes = [wintypes.POINT]
        user.WindowFromPoint.restype = wintypes.HWND
        user.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        user.GetAncestor.restype = wintypes.HWND
        user.GetWindow.argtypes = [wintypes.HWND,wintypes.UINT]
        user.GetWindow.restype = wintypes.HWND
        user.GetWindowRect.argtypes = [wintypes.HWND,ctypes.POINTER(wintypes.RECT)]
        user.GetWindowRect.restype = wintypes.BOOL

    def _init_pointer(self):
        user = self.user
        user.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
        user.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]


    def _client_geometry(self):
        self._require_owner()
        rect = wintypes.RECT()
        origin = wintypes.POINT()
        if not self.user.GetClientRect(self.hwnd, ctypes.byref(rect)) or not self.user.ClientToScreen(self.hwnd, ctypes.byref(origin)):
            raise RuntimeError("Cannot determine client area")
        x, y = origin.x, origin.y
        w, h = rect.right - rect.left, rect.bottom - rect.top
        vx, vy, vw, vh = (self.user.GetSystemMetrics(i) for i in (76, 77, 78, 79))
        if w < 2 or h < 2 or not (vx <= x and vy <= y and x+w <= vx+vw and y+h <= vy+vh):
            raise RuntimeError("Client area is not entirely within the virtual desktop")
        return x, y, x+w, y+h

    def _check_capture_area(self,geometry):
        # Check visible higher-Z-order window rectangles as well as sampled
        # client ownership. Fail conservatively on uncertainty or overlap.
        x,y,right,bottom=geometry
        seen={self.hwnd}
        above=self.user.GetWindow(self.hwnd,3)  # GW_HWNDPREV
        while above:
            if above in seen or len(seen)>=256:
                raise RuntimeError("Cannot verify client capture obstruction")
            seen.add(above)
            if self.user.IsWindowVisible(above) and not self.user.IsIconic(above):
                rect=wintypes.RECT()
                if not self.user.GetWindowRect(above,ctypes.byref(rect)):
                    raise RuntimeError("Cannot verify client capture obstruction")
                if max(x,rect.left)<min(right,rect.right) and max(y,rect.top)<min(bottom,rect.bottom):
                    raise RuntimeError("Client capture area may be obstructed")
            above=self.user.GetWindow(above,3)
        for fx in (.05,.5,.95):
            for fy in (.05,.5,.95):
                point=wintypes.POINT(x+round(fx*(right-x-1)),y+round(fy*(bottom-y-1)))
                if self.user.GetAncestor(self.user.WindowFromPoint(point),2)!=self.hwnd:
                    raise RuntimeError("Client capture area may be obstructed")

    def capture_diagnostics(self):
        return getattr(self,"_capture_diagnostics",None)

    def observe(self):
        self._geometry=None
        self._observed_region=None
        self._observed_at=None
        self._capture_diagnostics=dict(backend="pillow-client-desktop",geometry=None,
                                       occlusion_check="higher-Z-order rectangles and nine client samples",quality=None)
        self._check()
        geometry=self._client_geometry()
        self._capture_diagnostics["geometry"]=geometry
        region=getattr(self,"_capture_region",None)
        cropped=region_geometry(geometry,region)
        if region is not None:
            self._capture_diagnostics.update(capture_region=region,capture_geometry=cropped)
        self._check_capture_area(geometry)
        captured_at=time.monotonic()
        image=ImageGrab.grab(bbox=cropped,all_screens=True)
        self._check()
        if self._client_geometry()!=geometry or image.size!=(cropped[2]-cropped[0],cropped[3]-cropped[1]):
            raise RuntimeError("Client geometry changed during capture")
        self._check_capture_area(geometry)
        quality=capture_quality(image)
        self._capture_diagnostics["quality"]=quality
        if quality["suspect"] and not getattr(self,"_capture_only",False):
            raise RuntimeError("Native capture is suspect blank; use capture-only preview and verify the target")
        obs=replace(Observation.from_image(image,fast_png=getattr(self,'_fast_png',False)),
                    geometry=geometry,captured_at=captured_at)
        self._geometry=geometry
        self._observed_region=cropped
        self._observed_at=captured_at
        return obs

    def _wait(self, seconds, *, guard=None):
        deadline = time.monotonic() + seconds
        while True:
            self._check()
            if guard is not None:
                guard()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self._stopped.wait(min(.02, remaining))

    def _guard_control_receipt_binding(self):
        if getattr(self, "_control_receipt_binding", None) is not None:
            self._require_owner()
            # Keep rejecting until the outer binding has unwound; a callback
            # that catches this exception must not make the old attempt valid.
            self._control_receipt_binding = False
            raise RuntimeError("Cannot re-enter Windows control receipt binding")

    def bind_control_receipts(self, *, game, profile, revision, current_profile_scope,
                              before_new_input=None, opt_in=False):
        """Opt in to receipts on this already-authorized owner-thread broker."""
        self._require_owner()
        self._guard_control_receipt_binding()
        if (opt_in is not True or not callable(current_profile_scope)
                or (before_new_input is not None and not callable(before_new_input))
                or getattr(self, "_control_receipts", None) is not None
                or self._capture_only or not self._lease or self._observed_at is None):
            raise ValueError("An existing supervised input and capture scope is required")
        binding = object()
        self._control_receipt_binding = binding
        try:
            from .paired_control_sampling import SamplingScope
            from .windows_control_receipts import WindowsControlReceipts
            scope = SamplingScope("windows", game, self._control_target(), profile, revision,
                                  "pil-rgb-thumbnail-v1-" + pillow_version.replace(".", "_").lower(),
                                  self.action_capabilities, self._geometry, self._capture_region)
            source = WindowsControlReceipts(scope, self._require_owner,
                                            lambda: self._control_guard(scope, current_profile_scope),
                                            before_new_input)
            if not source.gate().idle or self._control_receipt_binding is not binding:
                raise RuntimeError("Cannot verify the current Windows sampling scope")
            self._control_receipts = source
            return source
        finally:
            self._control_receipt_binding = None

    def _control_target(self):
        return sha256(canonical((self.hwnd, self._window_identity)).encode("ascii")).hexdigest()

    def _control_guard(self, scope, current_profile_scope):
        self._check()
        profile_scope = current_profile_scope()
        if (type(profile_scope) is not tuple or len(profile_scope) != 2 or type(profile_scope[1]) is not int
                or profile_scope != (scope.profile, scope.revision) or not self._lease
                or self._capture_only or self._control_target() != scope.target
                or self.action_capabilities != scope.capabilities or self._geometry != scope.geometry
                or self._capture_region != scope.region
                or self._observed_region != region_geometry(scope.geometry, scope.region)):
            raise RuntimeError("Windows sampling scope changed")
        self._guard_geometry()
        self._check_capture_area(scope.geometry)
        relevant_keys = tuple(SPECIAL[k] if k in SPECIAL else ord(k.upper())
                              for k in scope.capabilities.keys)
        if any(self.user.GetAsyncKeyState(vk) & 0x8000 for vk in (1, 2, 4, 5, 6, *relevant_keys)):
            raise RuntimeError("Relevant Windows input is physically held")
        self._check()

    def dispatch_diagnostics(self):
        row=getattr(self,"_dispatch_diagnostics",None)
        return dict(row) if row is not None else None

    def _send(self,event):
        self._guard_control_receipt_binding()
        row=self._dispatch_diagnostics
        source = getattr(self, "_control_receipts", None)
        ticket = source._before_send(event) if source is not None else None
        if ticket is False:  # Cleanup for a press refused before transport.
            return
        row["attempted_events"]+=1
        try:
            win_input.dispatch(self.user,event)
        except BaseException:
            row["rejected_events"]+=1
            self._stopped.set()
            if source is not None:
                source._failed_send()
            raise
        row["accepted_events"]+=1
        if source is not None:
            source._after_send(ticket)

    def _key_event(self,vk,scan,flags,extra):
        self._send(win_input.keyboard(vk,flags))

    def _mouse_event(self,flags,dx,dy,data,extra):
        self._send(win_input.mouse(flags,data))

    def _guard_geometry(self):
        if self._geometry is None or self._client_geometry()!=self._geometry:
            raise RuntimeError("Client geometry changed since observation")

    def _keyboard(self, keys, duration):
        codes = _key_codes(keys)
        pressed = []
        self._check()
        if any(self.user.GetAsyncKeyState(vk) & 0x8000 for vk, _ in codes):
            raise RuntimeError("Key already held; stopping")
        try:
            for vk, flags in codes:
                self._check()
                self._guard_geometry()
                if self.user.GetAsyncKeyState(vk) & 0x8000:
                    raise RuntimeError("Key already held; stopping")
                # Record intent before injection, so an interruption still releases it.
                pressed.append((vk, flags))
                self._key_event(vk, 0, flags, 0)
            self._wait(duration,guard=self._guard_geometry)
        finally:
            failure = None
            for vk, flags in reversed(pressed):
                try:
                    self._key_event(vk, 0, flags | 2, 0)
                except BaseException as exc:
                    self._stopped.set()
                    if failure is None:
                        failure = exc
            if failure is not None:
                raise failure

    def _pointer_target(self, point):
        self._check()
        geometry = self._client_geometry()
        if self._geometry is None or geometry != self._geometry:
            raise RuntimeError("Client geometry changed since observation")
        cropped=region_geometry(geometry,getattr(self,"_capture_region",None))
        if getattr(self,"_observed_region",cropped)!=cropped:
            raise RuntimeError("Capture region changed since observation")
        target=region_point(cropped,point)
        if self.user.GetAncestor(self.user.WindowFromPoint(wintypes.POINT(*target)), 2) != self.hwnd:
            raise RuntimeError("Pointer target is not in the authorized game")
        return target

    def _cursor(self):
        point = wintypes.POINT()
        if not self.user.GetCursorPos(ctypes.byref(point)):
            raise RuntimeError("Cannot verify cursor position")
        return point.x, point.y

    def _move(self, point):
        target = self._pointer_target(point)
        if not self.user.SetCursorPos(*target):
            raise RuntimeError("Cannot move cursor")
        if self._cursor() != target or self._pointer_target(point) != target:
            raise RuntimeError("Pointer target changed")
        self._dispatch_diagnostics["cursor_verified_moves"]+=1
        return target

    def _mouse(self, action):
        if any(self.user.GetAsyncKeyState(vk) & 0x8000 for vk in (1, 2, 4, 5, 6)):
            raise RuntimeError("Mouse button already held; stopping")
        points = []
        if action.kind == "drag":
            count = max(1, (action.duration_ms + 19) // 20)
            points = [tuple(a + (b-a)*i/count for a,b in zip(action.point, action.end))
                      for i in range(1, count+1)]
            # Refuse known obstructions before pressing a button. Recheck each target
            # during the drag as the window or cursor can still change.
            for point in (action.point, *points):
                self._pointer_target(point)
        last = self._move(action.point)
        if action.kind == "move":
            return
        if any(self.user.GetAsyncKeyState(vk) & 0x8000 for vk in (1, 2, 4, 5, 6)):
            raise RuntimeError("Mouse button already held; stopping")
        if self._cursor() != self._pointer_target(action.point):
            raise RuntimeError("Cursor moved before input")
        if action.kind == "scroll":
            self._mouse_event(0x0800, 0, 0, action.ticks * 120 & 0xffffffff, 0)
            return
        down, up = _BUTTON_EVENTS[action.button]
        current = action.point

        def guard():
            if self._cursor() != last or self._pointer_target(current) != last:
                raise RuntimeError("Cursor or pointer target changed during mouse action")

        try:
            self._mouse_event(down, 0, 0, 0, 0)
            if action.kind == "click":
                self._wait(.025, guard=guard)
                guard()
            else:
                for point in points:
                    self._wait(action.duration_ms / 1000 / len(points), guard=guard)
                    guard()
                    last = self._move(point)
                    current = point
                guard()
        finally:
            try:
                self._mouse_event(up, 0, 0, 0, 0)
            except BaseException:
                self._stopped.set()
                raise

    def _control_events(self, action):
        self.action_capabilities.authorize(action)
        if isinstance(action, Action) or action.kind in ("hold", "chord"):
            codes = _key_codes((action.key,) if isinstance(action, Action) else action.keys)
            return tuple(win_input.keyboard(vk, flags) for vk, flags in codes) + tuple(
                win_input.keyboard(vk, flags | 2) for vk, flags in reversed(codes))
        if action.kind in ("click", "drag"):
            return tuple(win_input.mouse(flags) for flags in _BUTTON_EVENTS[action.button])
        if action.kind == "scroll":
            return (win_input.mouse(0x0800, action.ticks * 120 & 0xffffffff),)
        return ()  # Pointer-only move uses no SendInput events.

    def act(self, action):
        self._guard_control_receipt_binding()
        source = getattr(self, "_control_receipts", None)
        if source is None:
            return self._act(action)
        with source.track(action, lambda: self._control_events(action)):
            return self._act(action)

    def _act(self, action):
        self._guard_control_receipt_binding()
        self._dispatch_diagnostics=dict(backend="sendinput",attempted_events=0,accepted_events=0,
                                        rejected_events=0,cursor_verified_moves=0,completed=False,
                                        game_delivery_verified=False)
        if getattr(self,"_capture_only",False):
            raise RuntimeError("Capture-only session cannot dispatch input")
        self.action_capabilities.authorize(action)
        self._check()
        self._guard_geometry()
        # Recheck target ownership and age after the final expensive guard.
        self._check_capture_area(self._geometry)
        self._check()
        observed_at=getattr(self,"_observed_at",None)
        if observed_at is not None and not 0<=time.monotonic()-observed_at<=1:
            raise RuntimeError("Native observation is stale before dispatch")
        if isinstance(action, Action):
            self._keyboard((action.key,), .025)
        elif action.kind in ("hold", "chord"):
            self._keyboard(action.keys, action.duration_ms / 1000)
        else:
            self._mouse(action)
        self._dispatch_diagnostics["completed"]=True
        return Outcome()  # No trusted objective/reward source for arbitrary windows.

    def reset(self, seed):
        raise NotImplementedError("Automatic Windows game reset is not supported")

    def close(self):
        self._require_owner()
        self._closed.set()
        if self._watcher is not None and self._watcher.is_alive():
            self._watcher.join()
        try:
            if self._dpi_previous:
                if not self.user.SetThreadDpiAwarenessContext(self._dpi_previous):
                    raise RuntimeError("Cannot restore thread DPI awareness")
                self._dpi_previous = None
        finally:
            if self._lease:
                self.kernel.CloseHandle(self._lease)
                self._lease = None


def window_identity(hwnd):
    """Read window identity only; no capture or input."""
    if sys.platform != "win32":
        raise RuntimeError("Native Windows Python is required")
    user=ctypes.WinDLL("user32",use_last_error=True)
    user.GetWindowThreadProcessId.argtypes=[wintypes.HWND,ctypes.POINTER(wintypes.DWORD)]
    user.GetWindowThreadProcessId.restype=wintypes.DWORD
    pid=wintypes.DWORD()
    tid=user.GetWindowThreadProcessId(hwnd,ctypes.byref(pid))
    if not tid or not pid.value:
        raise RuntimeError("Cannot identify authorized game window")
    return tid,pid.value


def list_windows():
    if sys.platform != "win32":
        raise RuntimeError("Native Windows Python is required")
    user = ctypes.WinDLL("user32", use_last_error=True)
    user.IsWindowVisible.argtypes = [wintypes.HWND]
    user.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    windows = []
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    @callback_type
    def collect(hwnd, lparam):
        length = user.GetWindowTextLengthW(hwnd)
        if length and user.IsWindowVisible(hwnd):
            title = ctypes.create_unicode_buffer(length + 1)
            user.GetWindowTextW(hwnd, title, length + 1)
            windows.append((hwnd, title.value))
        return True
    user.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]
    user.EnumWindows(collect, 0)
    return windows
