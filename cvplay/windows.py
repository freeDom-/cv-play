"""Experimental Windows foreground-window capture and discrete keyboard taps."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
import threading
from PIL import ImageGrab
from .core import Action, Observation, Outcome

SPECIAL = {"up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27, "space": 0x20,
           "enter": 0x0D, "escape": 0x1B, "tab": 0x09, **{f"f{i}": 0x6F+i for i in range(1, 13)}}


class WindowsGame:
    def __init__(self, hwnd: int, allowed_keys: tuple[str, ...]):
        if sys.platform != "win32":
            raise RuntimeError("Native Windows Python is required")
        if not allowed_keys or "f12" in allowed_keys:
            raise ValueError("Explicit key allowlist required; F12 is reserved for stop")
        for key in allowed_keys:
            Action(key)
        self.hwnd, self.allowed_keys = hwnd, allowed_keys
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

    def observe(self):
        self._check()
        image = ImageGrab.grab(window=self.hwnd)
        self._check()
        return Observation.from_image(image)

    def act(self, action):
        if action.key not in self.allowed_keys:
            raise ValueError("Key not authorized")
        self._check()
        vk = SPECIAL.get(action.key) if action.key in SPECIAL else ord(action.key.upper())
        flags = 1 if action.key in ("up", "down", "left", "right") else 0
        self.user.keybd_event(vk, 0, flags, 0)
        try:
            self._stopped.wait(.025)
        finally:
            self.user.keybd_event(vk, 0, flags | 2, 0)
        return Outcome()  # No trusted objective/reward source for arbitrary windows.

    def reset(self, seed):
        raise NotImplementedError("Automatic Windows game reset is not supported")

    def close(self):
        self._closed.set()
        if self._watcher is not None and self._watcher.is_alive():
            self._watcher.join()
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
