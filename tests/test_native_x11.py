"""Opt-in real X11 tests. Run only on an isolated disposable Xvfb display."""
import os
import socket
import sys
import threading
import time

import pytest

pytestmark=pytest.mark.skipif(sys.platform!="linux" or os.environ.get("CVPLAY_X11_TEST")!="1",
                              reason="requires explicitly selected disposable Xvfb test display")


@pytest.fixture
def target():
    from Xlib import X,Xatom,display
    conn=display.Display()
    root=conn.screen().root
    window=root.create_window(40,50,320,240,0,conn.screen().root_depth,X.InputOutput,
        X.CopyFromParent,background_pixel=0x203040,
        event_mask=X.KeyPressMask|X.KeyReleaseMask|X.ButtonPressMask|X.ButtonReleaseMask)
    window.set_wm_name("cv-play X11 disposable fixture")
    window.set_wm_client_machine(socket.gethostname())
    window.change_property(conn.intern_atom("_NET_WM_PID"),Xatom.CARDINAL,32,[os.getpid()])
    window.map()
    window.set_input_focus(X.RevertToParent,X.CurrentTime)
    conn.sync()
    gc=window.create_gc(foreground=0xabcdef)
    window.fill_rectangle(gc,20,20,120,110)
    conn.sync()
    try:
        yield conn,window
    finally:
        window.destroy()
        conn.sync()
        conn.close()


def events(conn):
    conn.sync()
    result=[]
    while conn.pending_events():
        event=conn.next_event()
        result.append((event.type,getattr(event,"detail",None)))
    return result


def test_real_capture_input_and_region(target):
    from Xlib import X,XK
    from cvplay import x11
    from cvplay.actions import ExtendedAction
    from cvplay.core import Action
    conn,window=target
    identity=x11.window_identity(window.id)
    assert identity[0]==os.getpid() and identity[1]>0
    assert (window.id,"cv-play X11 disposable fixture") in x11.list_windows()
    game=x11.X11Game(window.id,("w",),extended=("click","drag"),buttons=("left",),
                     expected_identity=identity,capture_region=(.25,.25,.75,.75))
    try:
        obs=game.observe()
        assert obs.geometry==(40,50,360,290)
        assert obs.pixel(0,0)==(171,205,239)
        assert game.capture_diagnostics()["capture_geometry"]==(120,110,280,230)
        assert not game.capture_diagnostics()["quality"]["suspect"]
        assert game.act(Action("w")).reward is None
        code=conn.keysym_to_keycode(XK.string_to_keysym("w"))
        received=events(conn)
        assert (X.KeyPress,code) in received and (X.KeyRelease,code) in received
        assert game.dispatch_diagnostics()["accepted_events"]==2
        game.observe()
        click=ExtendedAction.parse({"kind":"click","point":[.5,.5],"button":"left"})
        game.act(click)
        received=events(conn)
        assert (X.ButtonPress,1) in received and (X.ButtonRelease,1) in received
        pointer=conn.screen().root.query_pointer()
        assert (pointer.root_x,pointer.root_y)==(200,170)
        game.observe()
        drag=ExtendedAction.parse({"kind":"drag","point":[.1,.1],"end":[.9,.9],
                                   "button":"left","duration_ms":100})
        game.act(drag)
        pointer=conn.screen().root.query_pointer()
        assert (pointer.root_x,pointer.root_y)==(263,217)
        assert not pointer.mask & X.Button1Mask
        assert not game.dispatch_diagnostics()["game_delivery_verified"]
    finally:
        game.close()


def test_preview_and_lease_fail_closed(target):
    from cvplay import x11
    from cvplay.core import Action
    conn,window=target
    identity=x11.window_identity(window.id)
    game=x11.X11Game(window.id,("w",),expected_identity=identity,capture_only=True)
    try:
        game.observe()
        with pytest.raises(RuntimeError,match="Capture-only"):
            game.act(Action("w"))
        assert game.dispatch_diagnostics()["attempted_events"]==0
        with pytest.raises(RuntimeError,match="Another cv-play"):
            x11.X11Game(window.id,("w",),expected_identity=identity)
    finally:
        game.close()


def test_geometry_focus_obstruction_and_stop(target):
    from Xlib import X
    from cvplay import x11
    from cvplay.core import Action
    conn,window=target
    identity=x11.window_identity(window.id)
    stop=threading.Event()
    game=x11.X11Game(window.id,("w",),expected_identity=identity,external_stop=stop)
    other=None
    try:
        game.observe()
        window.configure(x=45)
        conn.sync()
        with pytest.raises(RuntimeError,match="geometry"):
            game.act(Action("w"))
        assert game.dispatch_diagnostics()["attempted_events"]==0
        game.observe()
        root=conn.screen().root
        other=root.create_window(60,70,100,100,0,conn.screen().root_depth,X.InputOutput,
                                 X.CopyFromParent,background_pixel=0xffffff)
        other.map()
        conn.sync()
        with pytest.raises(RuntimeError,match="obstructed"):
            game.observe()
        other.set_input_focus(X.RevertToParent,X.CurrentTime)
        conn.sync()
        with pytest.raises(RuntimeError,match="foreground"):
            game.observe()
        other.destroy()
        other=None
        window.set_input_focus(X.RevertToParent,X.CurrentTime)
        gc=window.create_gc(foreground=0xabcdef)
        window.fill_rectangle(gc,20,20,120,110)
        conn.sync()
        game.observe()
        stop.set()
        with pytest.raises(InterruptedError):
            game.act(Action("w"))
        assert game.dispatch_diagnostics()["attempted_events"]==0
    finally:
        if other is not None:
            other.destroy()
        game.close()


def test_f12_stop_latches(target):
    from Xlib import X,XK
    from Xlib.ext import xtest
    from cvplay import x11
    from cvplay.core import Action
    conn,window=target
    game=x11.X11Game(window.id,("w",),expected_identity=x11.window_identity(window.id))
    code=conn.keysym_to_keycode(XK.string_to_keysym("F12"))
    try:
        game.observe()
        xtest.fake_input(conn,X.KeyPress,code)
        conn.sync()
        try:
            assert game._stopped.wait(1)
        finally:
            xtest.fake_input(conn,X.KeyRelease,code)
            conn.sync()
        with pytest.raises(InterruptedError):
            game.act(Action("w"))
        assert game.dispatch_diagnostics()["attempted_events"]==0
    finally:
        game.close()


def test_shared_native_scheduler_with_real_x11_target(tmp_path,target):
    from Xlib import X,XK
    from cvplay.actions import ActionCapabilities
    from cvplay.core import Action,Skill
    from cvplay.native_backend import get_native_backend
    from cvplay.native_hybrid import run_native_hybrid
    from cvplay.storage import Profile
    conn,window=target
    backend=get_native_backend("linux-x11")
    assert backend.supported()
    profile=Profile(tmp_path)
    report=run_native_hybrid(profile,window.id,ActionCapabilities(("w",)),
        [Skill(.2,.2,(171,205,239),0,Action("w"))],goal="fixture",authorize=True,
        expected_identity=backend.identity(window.id),environment="linux-x11",
        seconds=3,max_actions=1,max_requests=0,max_age_ms=1000)
    assert report["actions"]==1 and report["local_actions"]==1
    assert report["reward"] is None and not report["native_delivery_verified"]
    assert report["capture"]["backend"]=="x11-getimage-root-region"
    profile.check_environment("linux-x11")
    with pytest.raises(ValueError,match="different environment"):
        profile.check_environment("windows")
    code=conn.keysym_to_keycode(XK.string_to_keysym("w"))
    assert (X.KeyPress,code) in events(conn)


def test_wayland_and_remote_display_refused(monkeypatch):
    from cvplay import x11
    monkeypatch.setenv("WAYLAND_DISPLAY","wayland-0")
    assert not x11.available()
    monkeypatch.delenv("WAYLAND_DISPLAY")
    monkeypatch.setenv("DISPLAY","remote.example:0")
    assert not x11.available()


def test_mouse_only_crop_and_blank_preview(target):
    from Xlib import X
    from cvplay import x11
    from cvplay.actions import ExtendedAction
    from cvplay.core import Action
    conn,window=target
    identity=x11.window_identity(window.id)
    game=x11.X11Game(window.id,(),extended=("click",),buttons=("left",),
                     expected_identity=identity,capture_region=(.25,.25,.75,.75))
    try:
        game.observe()
        with pytest.raises(ValueError,match="allowlist"):
            game.act(Action("w"))
        assert game.dispatch_diagnostics()["attempted_events"]==0
        game.act(ExtendedAction.parse({"kind":"click","point":[.5,.5],"button":"left"}))
        received=events(conn)
        assert (X.ButtonPress,1) in received and (X.ButtonRelease,1) in received
        assert not any(kind in (X.KeyPress,X.KeyRelease) for kind,_ in received)
    finally:
        game.close()
    # The lower-right region is a uniform background, not a usable
    # observation for model or catalog dispatch.
    region=(.7,.7,.95,.95)
    preview=x11.X11Game(window.id,(),extended=("click",),buttons=("left",),
                        expected_identity=identity,capture_region=region,capture_only=True)
    try:
        preview.observe()
        assert preview.capture_diagnostics()["quality"]["suspect"]
    finally:
        preview.close()
    game=x11.X11Game(window.id,(),extended=("click",),buttons=("left",),
                     expected_identity=identity,capture_region=region)
    try:
        with pytest.raises(RuntimeError,match="suspect blank"):
            game.observe()
    finally:
        game.close()


@pytest.fixture
def managed_target(target):
    """Simulated EWMH reparenting, using real X windows, not a mock backend."""
    from Xlib import X,Xatom
    conn,window=target
    root=conn.screen().root
    frame=root.create_window(100,120,340,280,0,conn.screen().root_depth,X.InputOutput,
        X.CopyFromParent,background_pixel=0x777777)
    atom=conn.intern_atom("_NET_CLIENT_LIST")
    window.reparent(frame,10,30)
    frame.map()
    window.map()
    root.change_property(atom,Xatom.WINDOW,32,[window.id])
    window.set_input_focus(X.RevertToParent,X.CurrentTime)
    gc=window.create_gc(foreground=0xabcdef)
    window.fill_rectangle(gc,20,20,120,110)
    conn.sync()
    try:
        yield conn,window,frame
    finally:
        root.delete_property(atom)
        window.reparent(root,40,50)
        frame.destroy()
        conn.sync()


def test_managed_client_capture_input_and_crop(managed_target):
    from Xlib import X,XK
    from cvplay import x11
    from cvplay.actions import ExtendedAction
    from cvplay.core import Action
    conn,window,frame=managed_target
    assert (window.id,"cv-play X11 disposable fixture") in x11.list_windows()
    assert frame.id not in dict(x11.list_windows())
    game=x11.X11Game(window.id,("w",),extended=("click",),buttons=("left",),
        expected_identity=x11.window_identity(window.id),capture_region=(.25,.25,.75,.75))
    try:
        obs=game.observe()
        assert obs.geometry==(110,150,430,390)
        assert obs.pixel(0,0)==(171,205,239)
        assert game.capture_diagnostics()["capture_geometry"]==(190,210,350,330)
        assert game.capture_diagnostics()["frame_xid"]==str(frame.id)
        game.act(Action("w"))
        code=conn.keysym_to_keycode(XK.string_to_keysym("w"))
        received=events(conn)
        assert (X.KeyPress,code) in received and (X.KeyRelease,code) in received
        game.observe()
        game.act(ExtendedAction.parse({"kind":"click","point":[.5,.5],"button":"left"}))
        received=events(conn)
        assert (X.ButtonPress,1) in received and (X.ButtonRelease,1) in received
        pointer=conn.screen().root.query_pointer()
        assert (pointer.root_x,pointer.root_y)==(270,270)
        assert not game.dispatch_diagnostics()["game_delivery_verified"]
    finally:
        game.close()


@pytest.mark.parametrize("level",["frame","root"])
def test_managed_client_obstruction_refuses_dispatch(managed_target,level):
    from Xlib import X
    from cvplay import x11
    from cvplay.core import Action
    conn,window,frame=managed_target
    game=x11.X11Game(window.id,("w",),expected_identity=x11.window_identity(window.id))
    overlay=None
    try:
        game.observe()
        parent=frame if level=="frame" else conn.screen().root
        x,y=(20,40) if level=="frame" else (120,160)
        overlay=parent.create_window(x,y,20,20,0,conn.screen().root_depth,X.InputOutput,
            X.CopyFromParent,background_pixel=0xffffff)
        overlay.map()
        conn.sync()
        with pytest.raises(RuntimeError,match="obstructed"):
            game.act(Action("w"))
        assert game.dispatch_diagnostics()["attempted_events"]==0
    finally:
        if overlay is not None:
            overlay.destroy()
            conn.sync()
        game.close()


def test_managed_client_frame_change_latches_stop(managed_target):
    from cvplay import x11
    from cvplay.core import Action
    conn,window,frame=managed_target
    game=x11.X11Game(window.id,("w",),expected_identity=x11.window_identity(window.id))
    try:
        game.observe()
        frame.configure(x=105)
        conn.sync()
        with pytest.raises(RuntimeError,match="geometry"):
            game.act(Action("w"))
        assert game.dispatch_diagnostics()["attempted_events"]==0
        game.observe()
        window.reparent(conn.screen().root,110,150)
        window.map()
        conn.sync()
        with pytest.raises(RuntimeError,match="identity changed"):
            game.act(Action("w"))
        assert game.dispatch_diagnostics()["attempted_events"]==0
        with pytest.raises(InterruptedError):
            game.observe()
    finally:
        game.close()


def test_unlisted_reparented_client_refused(managed_target):
    from cvplay import x11
    conn,window,frame=managed_target
    conn.screen().root.delete_property(conn.intern_atom("_NET_CLIENT_LIST"))
    conn.sync()
    assert window.id not in dict(x11.list_windows())
    with pytest.raises(RuntimeError,match="managed client frame"):
        x11.window_identity(window.id)


def test_managed_client_must_fit_inside_frame(managed_target):
    from cvplay import x11
    conn,window,frame=managed_target
    frame.configure(width=200)
    conn.sync()
    game=x11.X11Game(window.id,("w",),expected_identity=x11.window_identity(window.id))
    try:
        with pytest.raises(RuntimeError,match="obstruction"):
            game.observe()
    finally:
        game.close()


def test_managed_client_list_removal_latches_stop(managed_target):
    from cvplay import x11
    from cvplay.core import Action
    conn,window,frame=managed_target
    game=x11.X11Game(window.id,("w",),expected_identity=x11.window_identity(window.id))
    try:
        game.observe()
        conn.screen().root.delete_property(conn.intern_atom("_NET_CLIENT_LIST"))
        conn.sync()
        with pytest.raises(RuntimeError,match="managed client frame"):
            game.act(Action("w"))
        assert game.dispatch_diagnostics()["attempted_events"]==0
        with pytest.raises(InterruptedError):
            game.observe()
    finally:
        game.close()


@pytest.mark.parametrize("edge",["top_left","bottom_right"])
def test_root_edge_crop_and_offscreen_refusal(target,edge):
    from Xlib import X
    from cvplay import x11
    from cvplay.actions import ExtendedAction
    conn,window=target
    root=conn.screen().root
    bounds=root.get_geometry()
    x,y=(0,0) if edge=="top_left" else (bounds.width-320,bounds.height-240)
    window.configure(x=x,y=y)
    conn.sync()
    gc=window.create_gc(foreground=0xabcdef)
    window.fill_rectangle(gc,20,20,120,110)
    conn.sync()
    game=x11.X11Game(window.id,(),extended=("click",),buttons=("left",),
        expected_identity=x11.window_identity(window.id),capture_region=(.25,.25,.75,.75))
    try:
        obs=game.observe()
        assert obs.geometry==(x,y,x+320,y+240)
        assert game.capture_diagnostics()["root_geometry"]==(0,0,bounds.width,bounds.height)
        assert obs.pixel(0,0)==(171,205,239)
        action=ExtendedAction("click",point=(.5,.5),button="left")
        game.act(action)
        assert (X.ButtonRelease,1) in events(conn)
        pointer=root.query_pointer()
        assert (pointer.root_x,pointer.root_y)==(x+160,y+120)
        game.observe()
        window.configure(x=-1 if edge=="top_left" else x+1)
        conn.sync()
        with pytest.raises(RuntimeError,match="virtual desktop"):
            game.act(action)
        assert game.dispatch_diagnostics()["attempted_events"]==0
        with pytest.raises(RuntimeError,match="virtual desktop"):
            game.observe()
    finally:
        game.close()


def test_root_dimensions_change_invalidates_observation(target,monkeypatch):
    from cvplay import x11
    from cvplay.core import Action
    conn,window=target
    game=x11.X11Game(window.id,("w",),expected_identity=x11.window_identity(window.id))
    try:
        game.observe()
        x,y,r,b=game.capture_diagnostics()["root_geometry"]
        # Inject only the changed root geometry reply; all other capture,
        # identity, and dispatch admission code uses the real X server.
        monkeypatch.setattr(game,"_root_geometry",lambda:(x,y,r+1,b))
        with pytest.raises(RuntimeError,match="root geometry changed since observation"):
            game.act(Action("w"))
        assert game.dispatch_diagnostics()["attempted_events"]==0
    finally:
        game.close()
