"""Interactive X11 qualification against a disposable process-owned window.

Capture-only by default. Explicit --authorize-input AND a click on the
fixture are required before bounded input. No game, model or network.
"""
import argparse
import json
import os
import socket
import sys
import threading
import time
import uuid

WIDTH,HEIGHT=320,240
START=(85,175,235,215)


def qualify(authorize_input=False,*,expect_managed=False):
    from cvplay import __version__
    from cvplay.live_diagnostics import failure
    from cvplay.live_diagnostics import build_revision
    from cvplay.native_readiness import check
    report=dict(schema=2,run_id=uuid.uuid4().hex,platform=sys.platform,
                backend="linux-x11",app_version=__version__,build_revision=build_revision(),
                input_authorized=authorize_input,expected_managed=expect_managed,
                fixture_delivery_verified=False,native_game_delivery_verified=False,
                model_endpoint_verified=False,checks={},status="failed")
    conn=env=window=None
    def require(name,condition):
        report["checks"][name]=bool(condition)
        if not condition:
            raise RuntimeError("Qualification check failed: "+name)
    try:
        report["readiness"]=check()
        require("server_prerequisites",report["readiness"]["ready"])
        from Xlib import X,XK,Xatom,Xutil,display
        from cvplay import x11
        from cvplay.core import Action
        from cvplay.actions import ExtendedAction
        from cvplay.capture_region import region_point
        from cvplay.x11_geometry import evidence,logical_regions
        conn=display.Display(x11.local_display())
        root=conn.screen().root
        window=root.create_window(40,50,WIDTH,HEIGHT,0,conn.screen().root_depth,
            X.InputOutput,X.CopyFromParent,background_pixel=0x203040,
            event_mask=X.ExposureMask|X.StructureNotifyMask|X.KeyPressMask|
                       X.KeyReleaseMask|X.ButtonPressMask|X.ButtonReleaseMask)
        window.set_wm_name("cv-play X11 interactive qualification")
        window.set_wm_class("cvplay-qualify","CVPlayQualify")
        window.set_wm_client_machine(socket.gethostname())
        window.change_property(conn.intern_atom("_NET_WM_PID"),Xatom.CARDINAL,32,[os.getpid()])
        window.change_property(conn.intern_atom("_NET_WM_WINDOW_TYPE"),Xatom.ATOM,32,
                               [conn.intern_atom("_NET_WM_WINDOW_TYPE_NORMAL")])
        window.set_wm_hints(flags=Xutil.InputHint,input=1)
        window.set_wm_normal_hints(flags=Xutil.PMinSize|Xutil.PMaxSize,
            min_width=WIDTH,min_height=HEIGHT,max_width=WIDTH,max_height=HEIGHT)
        protocols=conn.intern_atom("WM_PROTOCOLS")
        delete=conn.intern_atom("WM_DELETE_WINDOW")
        window.set_wm_protocols([delete])
        gc=window.create_gc(foreground=0xffffff)
        conn.sync()
        window.map()
        conn.sync()
        started=False
        start_pressed=False
        received=[]
        def paint():
            gc.change(foreground=0x203040)
            window.fill_rectangle(gc,0,0,WIDTH,HEIGHT)
            gc.change(foreground=0xabcdef)
            window.fill_rectangle(gc,20,20,120,110)
            if not started:
                gc.change(foreground=0x365f85)
                x,y,r,b=START
                window.fill_rectangle(gc,x,y,r-x,b-y)
                gc.change(foreground=0xffffff)
                window.draw_text(gc,30,155,"Keep this window focused")
                window.draw_text(gc,100,199,"Start qualification")
            conn.sync()
        def drain():
            pending=conn.pending_events()
            if pending>1024:
                raise RuntimeError("Fixture event budget exceeded")
            for _ in range(pending):
                event=conn.next_event()
                if event.type==X.Expose:
                    paint()
                elif event.type==X.DestroyNotify or (event.type==X.UnmapNotify and started) or (
                        event.type==X.ClientMessage and event.client_type==protocols):
                    raise InterruptedError("Fixture closed")
                elif event.type in (X.KeyPress,X.KeyRelease,X.ButtonPress,X.ButtonRelease):
                    if getattr(event,"send_event",False):
                        raise RuntimeError("Synthetic fixture event refused")
                    received.append((event.type,event.detail,getattr(event,"event_x",None),
                                     getattr(event,"event_y",None)))
        # Require a deliberate operator click in the fixture itself. Do not
        # programmatically focus or activate any window.
        end=time.monotonic()+30
        paint()
        while not started and time.monotonic()<end:
            drain()
            for kind,detail,x,y in received:
                inside=START[0]<=x<START[2] and START[1]<=y<START[3]
                if kind==X.ButtonPress and detail==1:
                    start_pressed=inside
                elif kind==X.ButtonRelease and detail==1:
                    started=start_pressed and inside
                    start_pressed=False
                    if started:
                        break
            received.clear()
            if not started:
                time.sleep(.02)
        require("operator_started",started)
        require("fixture_focused",x11.xid(conn.get_input_focus().focus)==window.id)
        paint()
        identity=x11.window_identity(window.id)
        require("own_process_window",identity[0]==os.getpid())
        parent=window.query_tree().parent
        managed=parent.id!=root.id
        report["managed"]=managed
        require("expected_management",not expect_managed or managed)
        stop=threading.Event()
        env=x11.X11Game(window.id,("a","s"),extended=("hold","chord","click","drag","scroll","move"),
                        buttons=("left",),expected_identity=identity,
                        capture_only=not authorize_input,external_stop=stop,
                        capture_region=(.25,.25,.75,.75))
        obs=env.observe()
        report["capture"]=env.capture_diagnostics()
        require("nonblank_capture",not report["capture"]["quality"]["suspect"])
        require("fixture_pixels",obs.pixel(0,0)==(171,205,239))
        x,y,r,b=obs.geometry
        require("client_geometry",r-x==WIDTH and b-y==HEIGHT)
        require("crop_geometry",tuple(report["capture"]["capture_geometry"])==(x+80,y+60,x+240,y+180))
        root_bounds=report["capture"]["root_geometry"]
        report["display_geometry"]=evidence(root_bounds,obs.geometry,logical_regions(conn,root_bounds))
        require("root_containment",True)
        require("stable_root_geometry",env._root_geometry()==root_bounds)
        def expect_events(name,action,expected,point=None):
            drain()
            received.clear()
            current=env.observe()
            require("stable_client_geometry",current.geometry==obs.geometry)
            require("stable_root_geometry",env.capture_diagnostics()["root_geometry"]==root_bounds)
            env.act(action)
            end=time.monotonic()+1
            while time.monotonic()<end:
                drain()
                if len(received)>=len(expected):
                    # Wait briefly for any extra key/button events. A matching
                    # prefix is not sufficient evidence of exact delivery.
                    time.sleep(.03)
                    drain()
                    break
                time.sleep(.01)
            require(name,[(k,d) for k,d,_,_ in received]==expected)
            details=env.dispatch_diagnostics()
            report["dispatch"][name]=details
            require(name+"_os_admitted",details["completed"] and details["accepted_events"]>0
                    and not details["rejected_events"])
            if point is not None:
                target=region_point(tuple(env.capture_diagnostics()["capture_geometry"]),point)
                require(name+"_cursor",env._cursor()==target)
                kind,detail,rx,ry=received[-1]
                require(name+"_receipt_point",kind==X.ButtonRelease and
                        (rx+current.geometry[0],ry+current.geometry[1])==target)
        if authorize_input:
            report["dispatch"]={}
            a=conn.keysym_to_keycode(XK.string_to_keysym("a"))
            s=conn.keysym_to_keycode(XK.string_to_keysym("s"))
            tap=[(X.KeyPress,a),(X.KeyRelease,a)]
            mouse=[(X.ButtonPress,1),(X.ButtonRelease,1)]
            expect_events("tap",Action("a"),tap)
            expect_events("hold",ExtendedAction("hold",keys=("a",),duration_ms=80),tap)
            expect_events("chord",ExtendedAction("chord",keys=("a","s"),duration_ms=80),
                          [(X.KeyPress,a),(X.KeyPress,s),(X.KeyRelease,s),(X.KeyRelease,a)])
            expect_events("click",ExtendedAction("click",point=(.5,.5),button="left"),mouse,(.5,.5))
            expect_events("drag",ExtendedAction("drag",point=(.2,.3),end=(.8,.7),
                          button="left",duration_ms=100),mouse,(.8,.7))
            expect_events("scroll",ExtendedAction("scroll",point=(.5,.5),ticks=1),
                          [(X.ButtonPress,4),(X.ButtonRelease,4)],(.5,.5))
            require("keys_released",not any(env._held(env._display,k) for k in (a,s)) and
                    not root.query_pointer().mask & x11.BUTTON_MASK)
        else:
            try:
                env.act(Action("a"))
            except RuntimeError as exc:
                require("capture_only_input_refused",str(exc)=="Capture-only session cannot dispatch input" and
                        env.dispatch_diagnostics()["attempted_events"]==0)
            else:
                require("capture_only_input_refused",False)
        require("stable_root_geometry",env._root_geometry()==root_bounds)
        stop.set()
        try:
            env.observe()
        except InterruptedError:
            require("external_stop_latched",True)
        else:
            require("external_stop_latched",False)
        if authorize_input:
            try:
                env.act(Action("a"))
            except InterruptedError:
                require("stopped_input_refused",env.dispatch_diagnostics()["attempted_events"]==0)
            else:
                require("stopped_input_refused",False)
        report["fixture_delivery_verified"]=authorize_input
        report["status"]="passed"
    except Exception as exc:
        report["failure"]=failure(exc,stage="interactive_fixture")
    finally:
        try:
            if env is not None:
                env.close()
        except Exception as exc:
            report["status"]="failed"
            report["fixture_delivery_verified"]=False
            report["cleanup_failure"]=failure(exc,stage="fixture_cleanup")
        try:
            if conn is not None:
                conn.close()
        except Exception as exc:
            report["status"]="failed"
            report["fixture_delivery_verified"]=False
            report["cleanup_failure"]=failure(exc,stage="fixture_cleanup")
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-input",action="store_true")
    parser.add_argument("--expect-managed",action="store_true",
                        help="Require a verified WM-managed client before input")
    args=parser.parse_args()
    if sys.platform!="linux":
        parser.error("Native Linux Python is required")
    report=qualify(args.authorize_input,expect_managed=args.expect_managed)
    print(json.dumps(report,indent=2))
    return 0 if report["status"]=="passed" else 1


if __name__=="__main__":
    raise SystemExit(main())
