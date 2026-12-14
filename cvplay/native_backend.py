"""Native target discovery and adapter construction, without implicit fallback.

The shared scheduler owns decisions, budgets and recording. Backends own
local target identity, capture/geometry/focus checks, input admission, stop
latching and release cleanup. Availability is not interactive qualification.
"""
from dataclasses import dataclass
from importlib import import_module
import sys


@dataclass(frozen=True)
class NativeBackend:
    environment: str
    module: str
    adapter: str
    platform: str
    target_field: str
    identity_fields: tuple[str, ...]
    identity_limits: tuple[int, ...]
    availability_check: str | None = None

    def supported(self):
        if sys.platform != self.platform:
            return False
        if self.availability_check is None:
            return True
        try:
            return bool(getattr(import_module(self.module),self.availability_check)())
        except (ImportError,RuntimeError,OSError):
            return False

    def valid_identity(self, identity):
        return (type(identity) is tuple and len(identity) == len(self.identity_fields)
                and all(type(value) is int and 1 <= value <= limit
                        for value, limit in zip(identity, self.identity_limits)))

    def target_metadata(self, target, identity=None):
        if type(target) is not int or not 1 <= target <= 2**64-1:
            raise ValueError("Invalid native target")
        if identity is not None and not self.valid_identity(identity):
            raise ValueError("Invalid native target identity")
        return {self.target_field:str(target), **dict(zip(
            self.identity_fields, identity if identity is not None else (None,)*len(self.identity_fields)))}

    def list_targets(self):
        return import_module(self.module).list_windows()

    def identity(self, target):
        identity=import_module(self.module).window_identity(target)
        if not self.valid_identity(identity):
            raise RuntimeError("Cannot identify authorized game window")
        return identity

    def open(self, target, caps, **options):
        factory=getattr(import_module(self.module),self.adapter)
        return factory(target,caps.keys,extended=caps.extended,buttons=caps.buttons,**options)

    def observed_identity(self, adapter):
        identity=getattr(adapter,"_window_identity",None)
        if identity is not None and not self.valid_identity(identity):
            raise RuntimeError("Cannot identify authorized game window")
        return identity


WINDOWS = NativeBackend("windows","cvplay.windows","WindowsGame","win32","hwnd",
                        ("tid","pid"),(2**32-1,2**32-1))
X11 = NativeBackend("linux-x11","cvplay.x11","X11Game","linux","xid",
                    ("pid","process_start_ticks"),(2**32-1,2**64-1),"available")


NATIVE_ENVIRONMENTS=("windows","linux-x11")


def get_native_backend(environment):
    # Only reviewed, explicitly registered implementations. Never import an
    # arbitrary module from a profile, model or request.
    if environment == "windows":
        return WINDOWS
    if environment == "linux-x11":
        return X11
    raise ValueError("Unsupported native backend")
