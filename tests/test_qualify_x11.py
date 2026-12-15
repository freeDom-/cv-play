"""End-to-end interactive qualification on a disposable Xvfb display only."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

pytestmark=pytest.mark.skipif(sys.platform!="linux" or os.environ.get("CVPLAY_X11_TEST")!="1",
                              reason="requires explicitly selected disposable Xvfb display")


@pytest.mark.parametrize("authorize",[False,True])
def test_interactive_x11_report(authorize):
    exercise_qualification(authorize)


def exercise_qualification(authorize,*,managed=False):
    from Xlib import X,display
    from Xlib.ext import xtest
    from cvplay import x11
    root_dir=Path(__file__).resolve().parents[1]
    command=[sys.executable,"-m","scripts.qualify_x11"]
    if authorize:
        command.append("--authorize-input")
    if managed:
        command.append("--expect-managed")
    conn=display.Display()
    root=conn.screen().root
    proc=subprocess.Popen(command,cwd=root_dir,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        # Simulate the deliberate Start click only inside the isolated test
        # display. The qualification program itself never activates a window.
        end=time.monotonic()+12
        chosen=None
        while time.monotonic()<end and proc.poll() is None:
            for target,title in x11.list_windows():
                if title!="cv-play X11 interactive qualification":
                    continue
                if x11.window_identity(target)[0]!=proc.pid:
                    continue
                w=conn.create_resource_object("window",target)
                origin=root.translate_coords(w,0,0)
                # The button paint is the fixture's readiness indication.
                image=root.get_image(origin.x+90,origin.y+180,1,1,X.ZPixmap,0xffffffff)
                if image is not None and bytes(image.data[:3])==b"\x85\x5f\x36":
                    chosen=w
                    break
            if chosen is not None:
                break
            time.sleep(.025)
        assert chosen is not None,"Qualification fixture did not become ready"
        chosen.set_input_focus(X.RevertToParent,X.CurrentTime)
        origin=root.translate_coords(chosen,0,0)
        xtest.fake_input(conn,X.MotionNotify,root=root.id,x=origin.x+160,y=origin.y+195)
        xtest.fake_input(conn,X.ButtonPress,1)
        conn.sync()
        time.sleep(.05)
        xtest.fake_input(conn,X.ButtonRelease,1)
        conn.sync()
        stdout,stderr=proc.communicate(timeout=20)
        report=json.loads(stdout)
        assert proc.returncode==0,(report,stderr)
        assert report["status"]=="passed" and report["managed"] is managed
        assert report["fixture_delivery_verified"] is authorize
        assert report["input_authorized"] is authorize
        assert not report["native_game_delivery_verified"] and not report["model_endpoint_verified"]
        from scripts.check_x11_reports import valid
        assert valid(report),report
        assert report["schema"]==2
        geometry=root.get_geometry()
        assert report["display_geometry"]["root"]==[0,0,geometry.width,geometry.height]
        assert not report["display_geometry"]["physical_monitors_verified"]
        assert not report["display_geometry"]["dpi_verified"]
        assert all(report["checks"].values())
        assert report["checks"]["external_stop_latched"]
        if authorize:
            assert report["checks"]["stopped_input_refused"]
            assert set(report["dispatch"])=={"tap","hold","chord","click","drag","scroll"}
        else:
            assert report["checks"]["capture_only_input_refused"] and "dispatch" not in report
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=5)
        conn.close()
