"""Win32 SendInput structures and checked single-event admission.

A successful count means Windows accepted an event, not that a game received
or interpreted it. Fixed-width fields keep the ABI testable off Windows.
"""
import ctypes

DWORD=ctypes.c_uint32
WORD=ctypes.c_uint16
LONG=ctypes.c_int32
ULONG_PTR=ctypes.c_size_t

class MouseInput(ctypes.Structure):
    _fields_=[("dx",LONG),("dy",LONG),("mouseData",DWORD),("dwFlags",DWORD),
              ("time",DWORD),("dwExtraInfo",ULONG_PTR)]

class KeyboardInput(ctypes.Structure):
    _fields_=[("wVk",WORD),("wScan",WORD),("dwFlags",DWORD),("time",DWORD),
              ("dwExtraInfo",ULONG_PTR)]

class HardwareInput(ctypes.Structure):
    _fields_=[("uMsg",DWORD),("wParamL",WORD),("wParamH",WORD)]

class InputUnion(ctypes.Union):
    _fields_=[("mi",MouseInput),("ki",KeyboardInput),("hi",HardwareInput)]

class Input(ctypes.Structure):
    _anonymous_=("event",)
    _fields_=[("type",DWORD),("event",InputUnion)]


def keyboard(vk,flags):
    return Input(type=1,ki=KeyboardInput(wVk=vk,dwFlags=flags))


def mouse(flags,data=0):
    return Input(type=0,mi=MouseInput(mouseData=data,dwFlags=flags))


def configure(user):
    user.SendInput.argtypes=[ctypes.c_uint,ctypes.POINTER(Input),ctypes.c_int]
    user.SendInput.restype=ctypes.c_uint


def dispatch(user,event):
    if user.SendInput(1,ctypes.byref(event),ctypes.sizeof(Input))!=1:
        # Windows does not reliably identify UIPI as the cause. Never claim
        # success from a zero return or try a less restricted injection path.
        raise RuntimeError("Windows rejected input event (SendInput)")
