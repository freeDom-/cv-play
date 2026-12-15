"""Explicit, read-only native readiness diagnostic.

Never run from status polling. The probe checks the same X server requirements
as adapter setup, without capturing pixels, selecting a target, or injecting
input. A child process bounds a blocked X server connection.
"""
import json
import os
import subprocess
import sys

MESSAGES={
    "ready":"Local X11 server prerequisites passed. Select and preview a game window; input remains separately authorized.",
    "disabled":"Start cv-play serve --enable-native to inspect native desktop prerequisites.",
    "platform":"Native Linux Python is required for the Linux X11 backend.",
    "session":"A local X11 display is required. Wayland, XWayland and remote displays are not supported.",
    "dependency":"Install the optional cv-play[x11] extra in this Python environment.",
    "configuration":"The X11 backend requires one uncomposited X screen.",
    "xtest":"The X server does not provide the required XTEST extension.",
    "format":"The X11 capture pixel format is unsupported.",
    "keyboard":"The X11 F12 stop key mapping is unsupported.",
    "connection":"Cannot verify the X11 connection. Check display access and server availability.",
    "timeout":"X11 readiness check exceeded its time budget.",
}
ERROR_CODES={
    "Local native X11 display is required":"session",
    "Unsupported X11 desktop composition or screen configuration":"configuration",
    "X11 XTEST input extension is unavailable":"xtest",
    "Unsupported X11 capture pixel format":"format",
}


def report(code):
    return dict(backend="linux-x11",ready=code=="ready",code=code,message=MESSAGES[code],
                capture_tested=False,input_tested=False,target_verified=False,
                input_authorized=False)


def probe_code():
    """Run only in the bounded worker (or an isolated fixture)."""
    if sys.platform!="linux":
        return "platform"
    if os.environ.get("WAYLAND_DISPLAY") or os.environ.get("XDG_SESSION_TYPE","") not in ("","x11"):
        return "session"
    try:
        from . import x11
    except ImportError:
        return "dependency"
    connection=None
    try:
        connection=x11._connect()
        symbol=x11.XK.string_to_keysym("F12")
        code=connection.keysym_to_keycode(symbol)
        if not code or connection.keycode_to_keysym(code,0)!=symbol:
            return "keyboard"
        return "ready"
    except RuntimeError as exc:
        return ERROR_CODES.get(str(exc),"connection")
    except Exception:
        # Never return paths, cookie contents, display credentials or raw X errors.
        return "connection"
    finally:
        if connection is not None:
            connection.close()


def check():
    if sys.platform!="linux":
        return report("platform")
    try:
        result=subprocess.run([sys.executable,"-m","cvplay.native_readiness"],
                              capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=5,check=False)
    except subprocess.TimeoutExpired:
        return report("timeout")
    except (OSError,ValueError):
        return report("connection")
    code=result.stdout.strip()
    if result.returncode!=0 or code not in MESSAGES or code in ("disabled","timeout"):
        code="connection"
    return report(code)


if __name__=="__main__":
    print(probe_code())
