"""Experimental Windows foreground-window capture and bounded input."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
import threading
import time
from dataclasses import replace
from PIL import ImageGrab
from .core import Action, Observation, Outcome
from .actions import ActionCapabilities

SPECIAL = {"up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27, "space": 0x20,
           "enter": 0x0D, "escape": 0x1B, "tab": 0x09, **{f"f{i}": 0x6F+i for i in range(1, 13)}}


class WindowsGame:
    def __init__(self, hwnd: int, allowed_keys: tuple[str, ...], *, extended=(), buttons=()):
        if sys.platform != "win32":
            raise RuntimeError("Native Windows Python is required")
        if (not allowed_keys and not extended) or "f12" in allowed_keys:
            raise ValueError("Explicit key allowlist required; F12 is reserved for stop")
        for key in allowed_keys:
            Action(key)
        self.action_capabilities = ActionCapabilities(allowed_keys, tuple(extended), tuple(buttons))
        self.hwnd, self.allowed_keys = hwnd, allowed_keys
        self._pointer = any(k in extended for k in ("move", "click", "scroll", "drag"))
        self._geometry = None
        self._dpi_previous = None
        self._owner_thread = threading.get_ident()
        self.user = ctypes.WinDLL("user32", use_last_error=True)
        self.user.GetForegroundWindow.restype = wintypes.HWND
        self.user.IsWindow.argtypes = [wintypes.HWND]
        self.user.IsWindowVisible.argtypes = [wintypes.HWND]
        self.user.IsIconic.argtypes = [wintypes.HWND]
        self.user.GetAsyncKeyState.argtypes = [ctypes.c_int]
        self.user.GetAsyncKeyState.restype = ctypes.c_short
        self.user.keybd_event.argtypes = [wintypes.BYTE, wintypes.BYTE, wintypes.DWORD, ctypes.c_size_t]
        self.user.keybd_event.restype = None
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
                if self.user.GetAsyncKeyState(0x7B) & 0x8000:
                    self._stopped.set()
                    return
        except Exception:
            self._stopped.set()  # Fail closed if polling fails.

    def _check(self):
        if self._closed.is_set() or self._stopped.is_set():
            raise InterruptedError("Input session stopped")
        if self.user.GetAsyncKeyState(0x7B) & 0x8000:
            self._stopped.set()
            raise InterruptedError("F12 stop requested")
        if not self.user.IsWindow(self.hwnd) or not self.user.IsWindowVisible(self.hwnd) or self.user.IsIconic(self.hwnd) or self.user.GetForegroundWindow() != self.hwnd:
            raise RuntimeError("Authorized game is not the visible foreground window")
        # Avoid injecting a key combination if the human holds modifiers.
        if any(self.user.GetAsyncKeyState(vk) & 0x8000 for vk in (0x10, 0x11, 0x12, 0x5B, 0x5C)):
            raise RuntimeError("Physical modifier held; stopping")

    def _init_pointer(self):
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
        user.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
        user.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        user.mouse_event.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
        user.mouse_event.restype = None

    def _client_geometry(self):
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError("Pointer session must remain on its owner thread")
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

    def observe(self):
        self._check()
        if self._pointer:
            geometry = self._client_geometry()
            image = ImageGrab.grab(bbox=geometry, all_screens=True)
            self._check()
            if self._client_geometry() != geometry or image.size != (geometry[2]-geometry[0], geometry[3]-geometry[1]):
                raise RuntimeError("Client geometry changed during capture")
            self._geometry = geometry
            return replace(Observation.from_image(image), geometry=geometry)
        image = ImageGrab.grab(window=self.hwnd)
        self._check()
        return Observation.from_image(image)

    def _wait(self, seconds):
        deadline = time.monotonic() + seconds
        while True:
            self._check()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self._stopped.wait(min(.02, remaining))

    def _keyboard(self, keys, duration):
        codes = [(SPECIAL[k] if k in SPECIAL else ord(k.upper()), int(k in ("up", "down", "left", "right"))) for k in keys]
        pressed = []
        try:
            for vk, flags in codes:
                self._check()
                if self.user.GetAsyncKeyState(vk) & 0x8000:
                    raise RuntimeError("Key already held; stopping")
                # Record intent before injection, so an interruption still releases it.
                pressed.append((vk, flags))
                self.user.keybd_event(vk, 0, flags, 0)
            self._wait(duration)
        finally:
            for vk, flags in reversed(pressed):
                self.user.keybd_event(vk, 0, flags | 2, 0)

    def _pointer_target(self, point):
        self._check()
        geometry = self._client_geometry()
        if self._geometry is None or geometry != self._geometry:
            raise RuntimeError("Client geometry changed since observation")
        x, y, right, bottom = geometry
        target = (x + round(point[0] * (right-x-1)), y + round(point[1] * (bottom-y-1)))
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
        return target

    def _mouse(self, action):
        if any(self.user.GetAsyncKeyState(vk) & 0x8000 for vk in (1, 2, 4, 5, 6)):
            raise RuntimeError("Mouse button already held; stopping")
        last = self._move(action.point)
        if action.kind == "move":
            return
        if any(self.user.GetAsyncKeyState(vk) & 0x8000 for vk in (1, 2, 4, 5, 6)):
            raise RuntimeError("Mouse button already held; stopping")
        if self._cursor() != self._pointer_target(action.point):
            raise RuntimeError("Cursor moved before input")
        if action.kind == "scroll":
            self.user.mouse_event(0x0800, 0, 0, action.ticks * 120 & 0xffffffff, 0)
            return
        down, up = {"left": (2, 4), "right": (8, 16), "middle": (32, 64)}[action.button]
        try:
            self.user.mouse_event(down, 0, 0, 0, 0)
            if action.kind == "click":
                self._wait(.025)
            else:
                count = max(1, (action.duration_ms + 19) // 20)
                for i in range(1, count+1):
                    self._wait(action.duration_ms / 1000 / count)
                    if self._cursor() != last:
                        raise RuntimeError("Cursor moved during drag")
                    point = tuple(a + (b-a)*i/count for a,b in zip(action.point, action.end))
                    last = self._move(point)
        finally:
            self.user.mouse_event(up, 0, 0, 0, 0)

    def act(self, action):
        self.action_capabilities.authorize(action)
        self._check()
        if isinstance(action, Action):
            self._keyboard((action.key,), .025)
        elif action.kind in ("hold", "chord"):
            self._keyboard(action.keys, action.duration_ms / 1000)
        else:
            self._mouse(action)
        return Outcome()  # No trusted objective/reward source for arbitrary windows.

    def reset(self, seed):
        raise NotImplementedError("Automatic Windows game reset is not supported")

    def close(self):
        self._closed.set()
        if self._watcher is not None and self._watcher.is_alive():
            self._watcher.join()
        try:
            if self._dpi_previous:
                if threading.get_ident() != self._owner_thread:
                    raise RuntimeError("Close pointer session on its owner thread")
                self.user.SetThreadDpiAwarenessContext(self._dpi_previous)
                self._dpi_previous = None
        finally:
            if self._lease:
                self.kernel.CloseHandle(self._lease)
                self._lease = None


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
