"""Conservative Windows deduplication metadata guard.

Never enable a privilege, modify an ACL, follow a reparse point or discard a
named stream. If full security information is inaccessible, refuse new links.
"""
from hashlib import sha256
import os


class UnverifiedMetadata(ValueError):
    pass


def fingerprint(path, info):
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    def refuse():
        raise UnverifiedMetadata("Windows frame metadata cannot be verified")

    # Reject special attributes rather than trying to preserve compressed,
    # encrypted, sparse, offline or other filesystem-specific representations.
    attrs = getattr(info, "st_file_attributes", None)
    if type(attrs) is not int or attrs & ~(0x1 | 0x2 | 0x4 | 0x20 | 0x80):
        refuse()
    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        advapi = ctypes.WinDLL("advapi32", use_last_error=True)
        get_security = advapi.GetFileSecurityW
        get_security.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p,
                                 wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
        get_security.restype = wintypes.BOOL
        # OWNER | GROUP | DACL | SACL. Do not enable SeSecurityPrivilege.
        security_information = 0xF
        needed = wintypes.DWORD()
        name = os.fspath(path.absolute())
        if get_security(name, security_information, None, 0, ctypes.byref(needed)):
            refuse()
        if ctypes.get_last_error() != 122 or not 1 <= needed.value <= 256 * 1024:
            refuse()
        buf = ctypes.create_string_buffer(needed.value)
        if not get_security(name, security_information, buf, len(buf), ctypes.byref(needed)):
            refuse()
        if not 1 <= needed.value <= len(buf):
            refuse()

        class StreamData(ctypes.Structure):
            _fields_ = [("size", ctypes.c_longlong), ("name", wintypes.WCHAR * 296)]

        first = kernel.FindFirstStreamW
        first.argtypes = [wintypes.LPCWSTR, ctypes.c_int, ctypes.POINTER(StreamData), wintypes.DWORD]
        first.restype = wintypes.HANDLE
        next_stream = kernel.FindNextStreamW
        next_stream.argtypes = [wintypes.HANDLE, ctypes.POINTER(StreamData)]
        next_stream.restype = wintypes.BOOL
        close = kernel.FindClose
        close.argtypes = [wintypes.HANDLE]
        close.restype = wintypes.BOOL
        data = StreamData()
        handle = first(name, 0, ctypes.byref(data), 0)
        if handle is None or handle == ctypes.c_void_p(-1).value:
            refuse()
        try:
            if data.name != "::$DATA" or data.size != info.st_size:
                refuse()
            # Any additional stream, or inability to enumerate, is unsafe.
            if next_stream(handle, ctypes.byref(data)) or ctypes.get_last_error() != 38:
                refuse()
        finally:
            if not close(handle):
                refuse()
        return sha256(attrs.to_bytes(4, "little") + buf.raw[:needed.value]).hexdigest()
    except (OSError, AttributeError, ctypes.ArgumentError) as exc:
        raise UnverifiedMetadata("Windows frame metadata cannot be verified") from exc
