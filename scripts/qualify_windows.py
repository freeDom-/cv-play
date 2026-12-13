"""Supervised real Windows qualification against a disposable local Tk window.

No model, game process, network, or profile is used. Capture is the default;
global input requires --authorize-input and an explicit click on our fixture.
"""
import argparse
import ctypes
from ctypes import wintypes
import json
import os
import sys
import time
import threading
import uuid


def ordered_events(events, expected):
    """Check delivery order, not merely membership (e.g. reverse chord release)."""
    remaining = iter(events)
    return all(any(actual == wanted for actual in remaining) for wanted in expected)


def exact_events(events,expected):
    """An isolated fixture must not mistake additional human input for receipt."""
    return list(events)==list(expected)


def monitor_snapshot(user, hwnd, geometry):
    class MonitorInfo(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                    ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]
    user.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    user.MonitorFromWindow.restype = wintypes.HANDLE
    user.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(MonitorInfo)]
    user.GetMonitorInfoW.restype = wintypes.BOOL
    handle = user.MonitorFromWindow(hwnd, 0)
    info = MonitorInfo()
    info.cbSize = ctypes.sizeof(info)
    if not handle or not user.GetMonitorInfoW(handle, ctypes.byref(info)):
        raise RuntimeError("Cannot identify fixture monitor")
    rect = info.rcMonitor
    bounds = [rect.left, rect.top, rect.right, rect.bottom]
    x, y, right, bottom = geometry
    return dict(bounds=bounds, primary=bool(info.dwFlags & 1),
                contains_client=bounds[0]<=x<right<=bounds[2] and bounds[1]<=y<bottom<=bounds[3])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-input", action="store_true",
                        help="Allow bounded input to the disposable test window only")
    parser.add_argument("--expect-dpi", type=int, choices=(96,120,144), help="Require actual fixture DPI before input")
    parser.add_argument("--expect-monitor", choices=("primary","secondary"), help="Require actual fixture monitor before input")
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("Native Windows Python is required")
    import tkinter as tk
    from cvplay.actions import ExtendedAction
    from cvplay.core import Action
    from cvplay.windows import WindowsGame, window_identity
    from cvplay import __version__
    from cvplay.live_diagnostics import failure

    # Create the fixture itself in per-monitor-v2 awareness. Otherwise
    # GetDpiForWindow can return the system/virtualized DPI instead.
    user = ctypes.WinDLL("user32", use_last_error=True)
    user.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
    user.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
    previous_dpi = user.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    if not previous_dpi:
        parser.error("Per-monitor-v2 DPI awareness is unavailable")
    root = tk.Tk()
    root.title("cv-play native qualification")
    root.geometry("480x320")
    root.resizable(False, False)
    canvas = tk.Canvas(root, bg="#286498", highlightthickness=0)
    canvas.pack(fill="both", expand=True)
    canvas.create_rectangle(20,90,100,220,fill="#e8a040",outline="")
    canvas.create_rectangle(380,90,460,220,fill="#40c080",outline="")
    canvas.create_text(240, 40, text="Click Start, then keep this window focused",
                       fill="white")
    events = []
    started = False
    closed = False

    def start():
        nonlocal started
        started = True
        canvas.focus_set()
        button.place_forget()

    def cancel():
        nonlocal closed
        closed = True

    root.protocol("WM_DELETE_WINDOW", cancel)
    button = tk.Button(root, text="Start qualification", command=start)
    button.place(relx=.5, rely=.85, anchor="center")
    for sequence, name in (("<KeyPress>", "key_down"), ("<KeyRelease>", "key_up"),
                           ("<ButtonPress-1>", "mouse_down"),
                           ("<ButtonRelease-1>", "mouse_up"),
                           ("<MouseWheel>", "wheel")):
        canvas.bind(sequence, lambda event, name=name: events.append(
            (name, event.keysym if name.startswith("key") else
             event.delta if name == "wheel" else event.num)))
    env = None
    report = {"schema": 3, "run_id":uuid.uuid4().hex, "platform": sys.platform, "app_version":__version__,
              "windows_build":sys.getwindowsversion().build,"input_authorized": args.authorize_input,
              "expected_dpi":args.expect_dpi,"expected_monitor":args.expect_monitor,
              "checks": {}, "status": "failed"}

    def pump():
        root.update()
        if closed:
            raise InterruptedError("Fixture closed")

    def require(name, condition):
        report["checks"][name] = bool(condition)
        if not condition:
            raise RuntimeError("Qualification check failed: " + name)

    def await_events(expected, timeout=1.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            pump()
            if exact_events(events, expected):
                return True
            time.sleep(.01)
        return False

    try:
        deadline = time.monotonic() + 30
        while not started:
            pump()
            if time.monotonic() >= deadline:
                raise TimeoutError("Operator did not start the fixture")
            time.sleep(.02)
        pump()
        user.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        user.GetAncestor.restype = wintypes.HWND
        hwnd = user.GetAncestor(root.winfo_id(), 2)
        identity = window_identity(hwnd)
        require("own_process_window", identity[1] == os.getpid())
        external_stop=threading.Event()
        env = WindowsGame(hwnd, ("a", "s") if args.authorize_input else (),
                          extended=("hold", "chord", "move", "click", "scroll", "drag") if args.authorize_input else ("move",),
                          buttons=("left",) if args.authorize_input else (), expected_identity=identity,
                          capture_only=not args.authorize_input,external_stop=external_stop)
        begin = time.monotonic()
        obs = env.observe()
        report["capture"]=env.capture_diagnostics()
        report["virtual_desktop"]=[env.user.GetSystemMetrics(i) for i in (76,77,78,79)]
        dpi=getattr(env.user,"GetDpiForWindow",None)
        if dpi is not None:
            dpi.argtypes=[wintypes.HWND]
            dpi.restype=wintypes.UINT
            report["window_dpi"]=dpi(hwnd) or None
        require("nonblank_capture",not report["capture"]["quality"]["suspect"])
        report["capture_ms"] = round((time.monotonic() - begin) * 1000, 2)
        require("client_geometry", obs.geometry is not None and
                obs.geometry[2] > obs.geometry[0] and obs.geometry[3] > obs.geometry[1])
        require("fixture_pixels", all(abs(a-b) <= 8 for a,b in
                zip(obs.pixel(.5, .5), (40,100,152))))
        report["monitor"]=monitor_snapshot(user,hwnd,obs.geometry)
        require("monitor_containment",report["monitor"]["contains_client"])
        require("requested_dpi",type(report.get("window_dpi")) is int and report["window_dpi"]>0 and
                (args.expect_dpi is None or report["window_dpi"]==args.expect_dpi))
        require("requested_monitor",args.expect_monitor is None or
                report["monitor"]["primary"]==(args.expect_monitor=="primary"))
        if args.authorize_input:
            cases = [
                ("tap", Action("a"), [("key_down","a"), ("key_up","a")]),
                ("hold", ExtendedAction("hold", keys=("a",), duration_ms=80),
                 [("key_down","a"), ("key_up","a")]),
                ("chord", ExtendedAction("chord", keys=("a","s"), duration_ms=80),
                 [("key_down","a"), ("key_down","s"), ("key_up","s"), ("key_up","a")]),
                ("click", ExtendedAction("click", point=(.5,.5), button="left"),
                 [("mouse_down",1), ("mouse_up",1)]),
                ("scroll", ExtendedAction("scroll", point=(.5,.5), ticks=1),
                 [("wheel",120)]),
                ("drag", ExtendedAction("drag", point=(.4,.5), end=(.6,.5),
                                       button="left", duration_ms=100),
                 [("mouse_down",1), ("mouse_up",1)]),
            ]
            # Verify physical cursor placement separately from queued Tk messages.
            pump()
            observed = env.observe()
            env.act(ExtendedAction("move", point=(.25,.5)))
            x, y, right, bottom = observed.geometry
            require("move", env._cursor() == (x + round(.25*(right-x-1)), y + round(.5*(bottom-y-1))))
            report["dispatch"]={}
            for name, action, expected in cases:
                pump()
                events.clear()
                env.observe()
                env.act(action)
                report["dispatch"][name]=env.dispatch_diagnostics()
                require(name+"_os_admitted",report["dispatch"][name]["completed"] and
                        report["dispatch"][name]["accepted_events"]>0 and not report["dispatch"][name]["rejected_events"])
                require(name, await_events(expected))
                if name == "drag":
                    x, y, right, bottom = env._geometry
                    require("drag_end", env._cursor() == (x + round(.6*(right-x-1)), y + round(.5*(bottom-y-1))))
            require("keys_released", not any(env.user.GetAsyncKeyState(vk) & 0x8000
                    for vk in (ord("A"), ord("S"), 1)))
            # Resize only the fixture. Refusal must precede any OS event.
            observed=env.observe()
            root.geometry("500x340")
            pump()
            resize_deadline=time.monotonic()+1
            while env._client_geometry()==observed.geometry and time.monotonic()<resize_deadline:
                pump()
                time.sleep(.01)
            require("fixture_geometry_changed",env._client_geometry()!=observed.geometry)
            try:
                env.act(Action("a"))
            except RuntimeError as exc:
                require("geometry_change_refused",str(exc)=="Client geometry changed since observation" and
                        env.dispatch_diagnostics()["attempted_events"]==0)
            else:
                require("geometry_change_refused",False)
            root.geometry("480x320")
            pump()
            env.observe()
        # Exercise the keyboard-only capture backend separately, with input
        # physically disabled, even in an input-authorized qualification.
        expected_geometry=env.observe().geometry
        env.close()
        env=None
        env=WindowsGame(hwnd,("a",),expected_identity=identity,capture_only=True,external_stop=external_stop)
        key_obs=env.observe()
        require("keyboard_only_client_geometry",key_obs.geometry==expected_geometry)
        require("keyboard_only_nonblank",not env.capture_diagnostics()["quality"]["suspect"])
        report["keyboard_only_capture"]=env.capture_diagnostics()
        env.close()
        env=None
        if args.authorize_input:
            env=WindowsGame(hwnd,(),extended=("click","drag"),buttons=("left",),
                            expected_identity=identity,external_stop=external_stop)
            pump()
            for name,action in (("pointer_only_click",ExtendedAction("click",point=(.5,.5),button="left")),
                                ("pointer_only_drag",ExtendedAction("drag",point=(.4,.5),end=(.6,.5),button="left",duration_ms=100))):
                events.clear()
                env.observe()
                env.act(action)
                report["dispatch"][name]=env.dispatch_diagnostics()
                require(name,await_events([("mouse_down",1),("mouse_up",1)]) and
                        report["dispatch"][name]["completed"] and report["dispatch"][name]["accepted_events"]==2)
                x,y,right,bottom=env._geometry
                point=action.end if action.kind=="drag" else action.point
                require(name+"_cursor",env._cursor()==(x+round(point[0]*(right-x-1)),y+round(point[1]*(bottom-y-1))))
                pump()
            external_stop.set()
            try:
                env.observe()
            except InterruptedError:
                require("external_stop_latched",True)
            else:
                require("external_stop_latched",False)
            try:
                env.act(ExtendedAction("click",point=(.5,.5),button="left"))
            except InterruptedError:
                require("stopped_input_refused",env.dispatch_diagnostics()["attempted_events"]==0)
            else:
                require("stopped_input_refused",False)
        else:
            env=WindowsGame(hwnd,("a",),expected_identity=identity,capture_only=True,external_stop=external_stop)
            try:
                env.act(Action("a"))
            except RuntimeError as exc:
                require("capture_only_input_refused",str(exc)=="Capture-only session cannot dispatch input" and
                        env.dispatch_diagnostics()["attempted_events"]==0)
            else:
                require("capture_only_input_refused",False)
            canvas.delete("all")
            pump()
            env.observe()
            require("uniform_preview_flagged",env.capture_diagnostics()["quality"]["suspect"])
            report["uniform_capture"]=env.capture_diagnostics()
            external_stop.set()
            try:
                env.observe()
            except InterruptedError:
                require("external_stop_latched",True)
            else:
                require("external_stop_latched",False)
        report["fixture_delivery_verified"]=bool(args.authorize_input)
        report["status"] = "passed"
    except Exception as exc:
        report["failure"] = failure(exc,stage="interactive_fixture")
    finally:
        try:
            if env is not None:
                env.close()
        except Exception as exc:
            report["status"] = "failed"
            report["cleanup_failure"] = failure(exc,stage="fixture_cleanup")
        root.destroy()
        if not user.SetThreadDpiAwarenessContext(previous_dpi):
            report["status"]="failed"
            report["dpi_cleanup_failed"]=True
        print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
