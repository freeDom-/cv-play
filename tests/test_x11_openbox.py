"""Real Openbox regression on an explicitly isolated, disposable Xvfb display.

Do not run this suite on an ordinary desktop. No model or game binaries needed.
"""
import os
import shlex
import socket
import subprocess
import sys
import time

import pytest

pytestmark=pytest.mark.skipif(sys.platform!="linux" or os.environ.get("CVPLAY_OPENBOX_TEST")!="1",
                              reason="requires explicitly selected disposable Xvfb/Openbox display")


def until(predicate,description,*,diagnostics=lambda:None,seconds=10):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        result=predicate()
        if result:
            return result
        time.sleep(.025)
    pytest.fail(f"Openbox fixture timed out: {description}; state={diagnostics()!r}")


def xid(value):
    return getattr(value,"id",value)


def client_ids(root,clients):
    from Xlib import Xatom
    prop=root.get_property(clients,Xatom.WINDOW,0,256)
    if prop is None:
        return None
    assert prop.format==32 and not prop.bytes_after
    return tuple(int(value) for value in prop.value)


@pytest.fixture(scope="module")
def openbox_desktop(tmp_path_factory):
    """One WM and control connection for the entire disposable X server.

    Restarting Openbox between tests races server reset/WM teardown. Keep the
    control connection alive until the WM exits, with per-test clients below.
    """
    from Xlib import X,Xatom,display,error
    conn=display.Display()
    root=conn.screen().root
    supporting=conn.intern_atom("_NET_SUPPORTING_WM_CHECK")
    clients=conn.intern_atom("_NET_CLIENT_LIST")
    selection=conn.intern_atom("WM_S0")
    work=tmp_path_factory.mktemp("openbox")
    log=work/"wm.log"
    started=work/"started"
    wm=None
    def state():
        return dict(wm_exit=wm.poll() if wm is not None else None,
                    wm_owner=xid(conn.get_selection_owner(selection)),
                    clients=client_ids(root,clients),
                    root_event_mask=root.get_attributes().all_event_masks,
                    startup_callback=started.is_file(),
                    log_tail=log.read_bytes()[-4096:].decode("utf-8","replace") if log.exists() else "")
    def ready():
        if wm.poll() is not None:
            pytest.fail(f"Openbox exited during initialization: {state()!r}")
        # Openbox invokes --startup only after its startup sequence. Root
        # properties alone can be visible before that sequence is complete.
        if not started.is_file():
            return False
        prop=root.get_property(supporting,Xatom.WINDOW,0,1)
        if (prop is None or prop.format!=32 or len(prop.value)!=1 or prop.bytes_after or
                xid(conn.get_selection_owner(selection))==X.NONE or
                not root.get_attributes().all_event_masks & X.SubstructureRedirectMask):
            return False
        # EWMH requires the supporting WM window to point back to itself.
        try:
            check=conn.create_resource_object("window",int(prop.value[0]))
            own=check.get_property(supporting,Xatom.WINDOW,0,1)
        except error.XError:
            return False
        return (own is not None and own.format==32 and not own.bytes_after and
                list(own.value)==[check.id] and client_ids(root,clients)==())
    try:
        assert root.get_property(supporting,Xatom.WINDOW,0,1) is None, "Use a fresh disposable Xvfb server"
        assert xid(conn.get_selection_owner(selection))==X.NONE, "An existing WM owns this display"
        with log.open("wb") as stream:
            wm=subprocess.Popen(["openbox","--sm-disable","--config-file","/etc/xdg/openbox/rc.xml",
                                 "--startup","touch "+shlex.quote(str(started))],
                                stdout=stream,stderr=subprocess.STDOUT)
            until(ready,"WM selection, redirect and EWMH initialization",diagnostics=state)
            yield conn,root,clients,wm,state
    finally:
        try:
            if wm is not None:
                if wm.poll() is None:
                    wm.terminate()
                try:
                    wm.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    wm.kill()
                    wm.wait(timeout=5)
        finally:
            conn.close()


@pytest.fixture
def desktop(openbox_desktop):
    from Xlib import display
    _,control_root,clients,wm,state=openbox_desktop
    assert wm.poll() is None,state()
    until(lambda:client_ids(control_root,clients)==(),"empty client list before test",diagnostics=state)
    conn=display.Display()
    try:
        yield conn,conn.screen().root,clients
    finally:
        # Closing only this test's X client destroys its windows. The WM and
        # control client remain connected and process the destroy notifications.
        conn.close()
        until(lambda:client_ids(control_root,clients)==(),"client cleanup after test",diagnostics=state)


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
    # Publish the full client identity/hints before asking the WM to map it.
    conn.sync()
    window.map()
    conn.sync()
    def ready():
        prop=root.get_property(clients,Xatom.WINDOW,0,256)
        return (prop is not None and window.id in prop.value and
                window.get_attributes().map_state==X.IsViewable and
                window.query_tree().parent.id!=root.id)
    def state():
        attributes=window.get_attributes()
        return dict(title=title,xid=window.id,clients=client_ids(root,clients),
                    map_state=attributes.map_state,parent=xid(window.query_tree().parent),
                    focus=xid(conn.get_input_focus().focus))
    until(ready,f"map and manage {title}",diagnostics=state)
    # Fixture owns the disposable desktop; production backend never activates a target.
    window.set_input_focus(X.RevertToParent,X.CurrentTime)
    gc=window.create_gc(foreground=0xabcdef)
    window.fill_rectangle(gc,20,20,120,110)
    conn.sync()
    until(lambda: xid(conn.get_input_focus().focus)==window.id,
          f"focus {title}",diagnostics=state)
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
    from Xlib import X
    from cvplay import x11
    from cvplay.core import Action
    from test_native_x11 import events
    conn,root,_=desktop
    window=managed_window(desktop,"CV Play first fixture")
    game=x11.X11Game(window.id,("w",),expected_identity=x11.window_identity(window.id))
    try:
        game.observe()
        other=managed_window(desktop,"CV Play second fixture")
        assert other.id!=window.id
        assert xid(conn.get_input_focus().focus)==other.id
        events(conn)  # Drain unrelated WM events before the refusal assertion.
        with pytest.raises(RuntimeError,match="foreground"):
            game.act(Action("w"))
        assert game.dispatch_diagnostics()["attempted_events"]==0
        assert not any(kind in (X.KeyPress,X.KeyRelease) for kind,_ in events(conn))
    finally:
        game.close()


@pytest.fixture
def managed_gameplay(openbox_desktop,monkeypatch):
    from cvplay import app_live
    _,root,clients,wm,state=openbox_desktop
    assert wm.poll() is None,state()
    until(lambda:client_ids(root,clients)==(),"empty client list before gameplay",diagnostics=state)
    # The existing event-driven fixtures also require explicit isolated-X11 opt-in.
    monkeypatch.setenv("CVPLAY_X11_TEST","1")
    monkeypatch.setattr(app_live,"FOCUS_DELAY",0)
    monkeypatch.delenv("CV_PLAY_API_KEY",raising=False)
    try:
        yield
    finally:
        until(lambda:client_ids(root,clients)==(),"gameplay client cleanup",diagnostics=state)


@pytest.mark.parametrize("effort",["off","low"])
def test_openbox_model_menu_workflow(tmp_path,effort,managed_gameplay):
    from test_native_menu_x11 import exercise_menu
    exercise_menu(tmp_path,effort,managed=True)


def test_openbox_persistent_control_workflow(tmp_path,managed_gameplay):
    from test_native_control_x11 import exercise_control_memory
    exercise_control_memory(tmp_path,managed=True)


@pytest.mark.parametrize("authorize",[False,True])
def test_openbox_interactive_qualification(authorize,managed_gameplay):
    from test_qualify_x11 import exercise_qualification
    exercise_qualification(authorize,managed=True)
