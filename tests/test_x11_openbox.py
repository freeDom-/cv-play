"""Real Openbox regression on an explicitly isolated, disposable Xvfb display.

Do not run this suite on an ordinary desktop. No model or game binaries needed.
"""
import os
import socket
import subprocess
import sys
import time

import pytest

pytestmark=pytest.mark.skipif(sys.platform!="linux" or os.environ.get("CVPLAY_OPENBOX_TEST")!="1",
                              reason="requires explicitly selected disposable Xvfb/Openbox display")


def until(predicate,seconds=5):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        result=predicate()
        if result:
            return result
        time.sleep(.025)
    pytest.fail("Openbox fixture did not reach expected state")


@pytest.fixture
def desktop():
    from Xlib import X,Xatom,display
    conn=display.Display()
    root=conn.screen().root
    supporting=conn.intern_atom("_NET_SUPPORTING_WM_CHECK")
    clients=conn.intern_atom("_NET_CLIENT_LIST")
    assert root.get_property(supporting,Xatom.WINDOW,0,1) is None, "Use a fresh disposable Xvfb server"
    wm=subprocess.Popen(["openbox","--sm-disable","--config-file","/etc/xdg/openbox/rc.xml"],
                        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        until(lambda: wm.poll() is None and root.get_property(supporting,Xatom.WINDOW,0,1))
        until(lambda: root.get_property(clients,Xatom.WINDOW,0,256))
        yield conn,root,clients
    finally:
        try:
            conn.close()
        finally:
            wm.terminate()
            try:
                wm.wait(timeout=5)
            except subprocess.TimeoutExpired:
                wm.kill()
                wm.wait(timeout=5)


def managed_window(desktop,title):
    from Xlib import X,Xatom,Xutil
    conn,root,clients=desktop
    window=root.create_window(40,50,320,240,0,conn.screen().root_depth,X.InputOutput,
        X.CopyFromParent,background_pixel=0x203040,
        event_mask=X.KeyPressMask|X.KeyReleaseMask|X.ButtonPressMask|X.ButtonReleaseMask)
    window.set_wm_name(title)
    window.set_wm_class("cvplay-test","CVPlayTest")
    window.set_wm_client_machine(socket.gethostname())
    window.change_property(conn.intern_atom("_NET_WM_PID"),Xatom.CARDINAL,32,[os.getpid()])
    window.change_property(conn.intern_atom("_NET_WM_WINDOW_TYPE"),Xatom.ATOM,32,
        [conn.intern_atom("_NET_WM_WINDOW_TYPE_NORMAL")])
    window.set_wm_hints(flags=Xutil.InputHint,input=1)
    window.set_wm_normal_hints(flags=Xutil.PMinSize|Xutil.PMaxSize,
        min_width=320,min_height=240,max_width=320,max_height=240)
    window.map()
    conn.sync()
    def ready():
        prop=root.get_property(clients,Xatom.WINDOW,0,256)
        return (prop is not None and window.id in prop.value and
                window.get_attributes().map_state==X.IsViewable and
                window.query_tree().parent.id!=root.id)
    until(ready)
    # Fixture owns the disposable desktop; production backend never activates a target.
    window.set_input_focus(X.RevertToParent,X.CurrentTime)
    gc=window.create_gc(foreground=0xabcdef)
    window.fill_rectangle(gc,20,20,120,110)
    conn.sync()
    until(lambda: getattr(conn.get_input_focus().focus,"id",None)==window.id)
    return window


def test_openbox_native_capture_crop_and_delivery(desktop):
    from Xlib import X,XK
    from cvplay import x11
    from cvplay.actions import ExtendedAction
    from cvplay.core import Action
    from test_native_x11 import events
    conn,root,_=desktop
    window=managed_window(desktop,"CV Play Openbox fixture")
    frame=window.query_tree().parent
    assert frame.query_tree().parent.id==root.id
    assert (window.id,"CV Play Openbox fixture") in x11.list_windows()
    assert frame.id not in dict(x11.list_windows())
    game=x11.X11Game(window.id,("w",),extended=("click",),buttons=("left",),
        expected_identity=x11.window_identity(window.id),capture_region=(.25,.25,.75,.75))
    try:
        obs=game.observe()
        origin=root.translate_coords(window,0,0)
        x,y=origin.x,origin.y
        assert obs.geometry==(x,y,x+320,y+240)
        assert obs.pixel(0,0)==(171,205,239)
        assert game.capture_diagnostics()["capture_geometry"]==(x+80,y+60,x+240,y+180)
        assert game.capture_diagnostics()["frame_xid"]==str(frame.id)
        game.act(Action("w"))
        code=conn.keysym_to_keycode(XK.string_to_keysym("w"))
        received=events(conn)
        assert (X.KeyPress,code) in received and (X.KeyRelease,code) in received
        game.observe()
        game.act(ExtendedAction.parse({"kind":"click","point":[.5,.5],"button":"left"}))
        received=events(conn)
        assert (X.ButtonPress,1) in received and (X.ButtonRelease,1) in received
        pointer=root.query_pointer()
        assert (pointer.root_x,pointer.root_y)==(x+160,y+120)
        assert not game.dispatch_diagnostics()["game_delivery_verified"]
    finally:
        game.close()


def test_openbox_focus_loss_refuses_input(desktop):
    from cvplay import x11
    from cvplay.core import Action
    conn,root,_=desktop
    window=managed_window(desktop,"CV Play first fixture")
    game=x11.X11Game(window.id,("w",),expected_identity=x11.window_identity(window.id))
    try:
        game.observe()
        other=managed_window(desktop,"CV Play second fixture")
        assert other.id!=window.id
        with pytest.raises(RuntimeError,match="foreground"):
            game.act(Action("w"))
        assert game.dispatch_diagnostics()["attempted_events"]==0
    finally:
        game.close()
