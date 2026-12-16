"""Real headless Wayland compositor smoke fixture; not a capture test."""
import os
import re
import signal
import subprocess
import sys
import time

import pytest

requires_weston=pytest.mark.skipif(sys.platform!="linux" or os.environ.get("CVPLAY_WESTON_TEST")!="1",
                                    reason="requires explicitly isolated Weston qualification")


def stop_group(process):
    # Weston can spawn shell helpers. Kill only the group we created.
    try:
        os.killpg(process.pid,signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid,signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=3)


def wait_until(predicate,process,log,seconds=10):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline and process.poll() is None:
        if predicate():
            return
        time.sleep(.025)
    pytest.fail(f"Fixture did not become ready: {log.read_bytes()[:65536]!r}")


def frame_callback_seen(trace):
    # Match the callback requested on a surface, not a wl_display.sync
    # callback during initial registry discovery. Require a buffer attach,
    # configure acknowledgement and commit before the corresponding done.
    surface=r"wl_surface[@#](\d+)"
    for request in re.finditer(surface+r"\.frame\(new id wl_callback[@#](\d+)\)",trace):
        sid,cid=request.groups()
        before=trace[:request.start()]
        after=trace[request.end():]
        if not re.search(r"xdg_surface[@#]\d+\.ack_configure\(",before):
            continue
        # simple-shm may attach immediately before or after requesting frame.
        commit=re.search(r"wl_surface[@#]"+sid+r"\.commit\(",after)
        if commit is None:
            continue
        if not re.search(r"wl_surface[@#]"+sid+r"\.attach\(wl_buffer[@#]\d+,",
                         before+after[:commit.start()]):
            continue
        if re.search(r"wl_callback[@#]"+cid+r"\.done\(",after[commit.end():]):
            return True
    return False


def test_frame_callback_trace_requires_surface_commit():
    trace="""xdg_surface@5.ack_configure(42)
 -> wl_surface@7.attach(wl_buffer@8, 0, 0)
 -> wl_surface@7.frame(new id wl_callback@9)
 -> wl_surface@7.commit()
wl_callback@9.done(123)
"""
    assert frame_callback_seen(trace)
    assert not frame_callback_seen(trace.replace("wl_callback@9.done", "wl_callback@10.done"))
    assert not frame_callback_seen(trace.replace("wl_surface@7.commit", "wl_surface@6.commit"))
    assert not frame_callback_seen(trace.replace("wl_surface@7.attach", "wl_surface@6.attach"))
    assert not frame_callback_seen(trace.replace("ack_configure", "configure"))
    assert not frame_callback_seen(" -> wl_display@1.sync(new id wl_callback@9)\nwl_callback@9.done(123)")


@requires_weston
def test_headless_compositor_fixture(tmp_path):
    runtime=tmp_path/"runtime"
    runtime.mkdir(mode=0o700)
    home=tmp_path/"home"
    home.mkdir()
    display="cvplay-fixture"
    # Allowlist environment: never inherit host DISPLAY, WAYLAND_SOCKET,
    # WAYLAND_DISPLAY, D-Bus address, or user compositor configuration.
    env={"PATH":os.environ["PATH"],"HOME":str(home),"XDG_RUNTIME_DIR":str(runtime),
         "XDG_CONFIG_HOME":str(home/"config"),"XDG_SESSION_TYPE":"wayland","LC_ALL":"C"}
    server_log=tmp_path/"weston.log"
    client_log=tmp_path/"client.log"
    with server_log.open("wb") as out, client_log.open("wb") as trace:
        server=subprocess.Popen(
            ["weston","--backend=headless-backend.so","--renderer=pixman",
             "--socket="+display,"--width=800","--height=600","--idle-time=0","--no-config"],
            env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        client=None
        server_stopped=False
        try:
            wait_until(lambda:(runtime/display).is_socket(),server,server_log)
            client_env={**env,"WAYLAND_DISPLAY":display,"WAYLAND_DEBUG":"client"}
            client=subprocess.Popen(["weston-simple-shm"],env=client_env,
                                    stdout=trace,stderr=subprocess.STDOUT,start_new_session=True)
            def ready():
                with client_log.open("rb") as stream:
                    return frame_callback_seen(stream.read(262144).decode("utf-8","replace"))
            wait_until(ready,client,client_log)
            assert server.poll() is None and client.poll() is None
            # Server loss must end the actual fixture client. No fallback
            # display exists in its private runtime and allowlisted env.
            stop_group(server)
            server_stopped=True
            client.wait(timeout=5)
            assert client.poll() is not None
        finally:
            if client is not None:
                stop_group(client)
            if not server_stopped:
                stop_group(server)
