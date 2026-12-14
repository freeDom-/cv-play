"""Native application integration on an explicitly isolated Xvfb display."""
from contextlib import contextmanager
import os
import sys
import threading

import pytest

from cvplay.app_service import Application, Server
from test_app_service import request
from test_app_training import call, wait
from test_native_x11 import target, events

pytestmark=pytest.mark.skipif(sys.platform!="linux" or os.environ.get("CVPLAY_X11_TEST")!="1",
                              reason="requires explicitly selected disposable Xvfb display")


@contextmanager
def native_server(root,*,enabled=True):
    app=Application(root,enable_native=enabled)
    with Server(app) as server:
        thread=threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()
            app.close()


def create_profile(server,keys=("w",),extended=(),buttons=()):
    return call(server,"POST","profiles",{"label":"X11 test","game":"linux-x11",
        "capabilities":{"keys":list(keys),"extended":list(extended),"buttons":list(buttons)}})


def select_target(server,window):
    row=next(row for row in call(server,"GET","live/targets/linux-x11") if row["xid"]==str(window.id))
    return {key:row[key] for key in ("xid","pid","process_start_ticks")}


def test_native_linux_api_capture_catalog_and_scope(tmp_path,target,monkeypatch):
    from Xlib import X,XK
    from cvplay import app_live
    monkeypatch.setattr(app_live,"FOCUS_DELAY",0)  # Fixture owns isolated display.
    conn,window=target
    with native_server(tmp_path) as server:
        status=call(server,"GET","status")
        assert status["native_backends"]=={"windows":False,"linux-x11":True}
        assert status["native_enabled"] is False
        assert request(server,"GET","/api/v1/live/windows")[0]==400
        profile=create_profile(server)
        selected=select_target(server,window)
        body=dict(profile=profile["id"],mode="preview",seconds=1,window=selected,
                  authorize=True,catalog=[])
        assert request(server,"POST","/api/v1/live/start",body|{"authorize":False})[0]==400
        assert request(server,"POST","/api/v1/live/start",body|{"window":{"hwnd":"1","pid":1,"tid":1}})[0]==400
        invalid=selected|{"process_start_ticks":str(int(selected["process_start_ticks"])+1)}
        assert request(server,"POST","/api/v1/live/start",body|{"window":invalid})[0]==400
        assert request(server,"POST","/api/v1/live/start",body|{"window":selected|{"process_start_ticks":1}})[0]==400
        row=wait(server,call(server,"POST","live/start",body)["id"])
        assert row["state"]=="complete",row
        assert row["result"]["actions"]==row["result"]["http_requests"]==0
        assert row["progress"]["preview_jpeg"]
        assert not events(conn)
        skill=dict(x=.2,y=.2,rgb=[171,205,239],tolerance=0,key="w")
        row=wait(server,call(server,"POST","live/start",body|{"mode":"play","catalog":[skill]})["id"])
        assert row["state"]=="complete",row
        assert row["result"]["local_actions"]>0
        result=row["result"]
        assert result["http_requests"]==0 and not result["native_delivery_verified"],row
        if result.get("recording_complete") is False:
            # Deadline expiry between recording and admission is legitimate,
            # but must be explicit, incomplete and without a dispatched pair.
            assert result["dispatch_refusal"]=="deadline" and result["stop"]=="deadline before dispatch",row
        code=conn.keysym_to_keycode(XK.string_to_keysym("w"))
        assert (X.KeyPress,code) in events(conn)


def test_native_disabled_does_not_discover_linux_targets(tmp_path,target):
    with native_server(tmp_path,enabled=False) as server:
        assert not call(server,"GET","status")["native_backends"]["linux-x11"]
        assert request(server,"GET","/api/v1/live/targets/linux-x11")[0]==400
        profile=create_profile(server)
        assert profile["game"]=="linux-x11"
        assert request(server,"POST","/api/v1/live/start",dict(profile=profile["id"],
            mode="preview",seconds=1,window=None,authorize=True,catalog=[]))[0]==400
