"""Native registry qualification only; no desktop or portal interaction."""
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time

import pytest

pytestmark=pytest.mark.skipif(sys.platform!="linux" or os.environ.get("CVPLAY_PIPEWIRE_TEST")!="1",
    reason="requires explicitly isolated PipeWire qualification environment")

ROOT=Path(__file__).resolve().parents[1]


def compile_helper(source,output):
    flags=shlex.split(subprocess.check_output(
        ["pkg-config","--cflags","--libs","libpipewire-0.3"],text=True,timeout=10))
    subprocess.run(["cc","-Wall","-Wextra","-O2",str(ROOT/source),"-o",str(output),*flags],
                   check=True,timeout=30)


def terminate(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)


@pytest.fixture
def isolated(tmp_path):
    runtime=tmp_path/"runtime"
    runtime.mkdir(mode=0o700)
    # Do not inherit a desktop socket path, configuration or remote name.
    home=tmp_path/"home"
    home.mkdir()
    env={"PATH":os.environ["PATH"],"HOME":str(home),"XDG_RUNTIME_DIR":str(runtime),
         "PIPEWIRE_RUNTIME_DIR":str(runtime),"PIPEWIRE_REMOTE":"pipewire-0",
         "XDG_CONFIG_HOME":str(home/"config"),"LC_ALL":"C"}
    if "DBUS_SESSION_BUS_ADDRESS" in os.environ:
        env["DBUS_SESSION_BUS_ADDRESS"]=os.environ["DBUS_SESSION_BUS_ADDRESS"]
    helper=tmp_path/"identity"
    source=tmp_path/"source"
    compile_helper("native/pipewire_identity.c",helper)
    compile_helper("tests/fixtures/pipewire_video_source.c",source)
    sockpath=runtime/"pipewire-0"
    with (tmp_path/"daemon.log").open("wb") as daemon_log, (tmp_path/"source.log").open("wb") as source_log:
        daemon=subprocess.Popen(["pipewire"],env=env,stdout=daemon_log,stderr=subprocess.STDOUT)
        producer=None
        try:
            end=time.monotonic()+8
            while not sockpath.is_socket() and daemon.poll() is None and time.monotonic()<end:
                time.sleep(.025)
            assert sockpath.is_socket() and daemon.poll() is None,(tmp_path/"daemon.log").read_text(errors="replace")
            producer=subprocess.Popen([str(source)],env=env,stdout=source_log,stderr=subprocess.STDOUT)
            end=time.monotonic()+10
            node=None
            while time.monotonic()<end and producer.poll() is None:
                try:
                    rows=json.loads(subprocess.check_output(["pw-dump"],env=env,stderr=subprocess.DEVNULL,
                                                           timeout=2))
                except (subprocess.TimeoutExpired,subprocess.CalledProcessError,ValueError):
                    continue
                nodes=[r for r in rows if r.get("type")=="PipeWire:Interface:Node" and
                       r.get("info",{}).get("props",{}).get("node.name")=="cvplay-isolated-video"]
                if len(nodes)==1:
                    node=nodes[0]
                    break
                time.sleep(.05)
            assert node is not None,((tmp_path/"daemon.log").read_text(errors="replace"),
                                     (tmp_path/"source.log").read_text(errors="replace"))
            serial=int(node["info"]["props"]["object.serial"])
            yield helper,sockpath,env,node["id"],serial,producer
        finally:
            if producer is not None:
                terminate(producer)
            terminate(daemon)


def probe(helper,sockpath,env,node,serial):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
        sock.settimeout(2)
        sock.connect(str(sockpath))
        sock.settimeout(None)
        return subprocess.run([str(helper),str(sock.fileno()),str(node),str(serial)],
                              env=env,pass_fds=(sock.fileno(),),capture_output=True,
                              text=True,timeout=5)


def test_exact_video_node_identity(isolated):
    helper,path,env,node,serial,producer=isolated
    good=probe(helper,path,env,node,serial)
    assert good.returncode==0 and good.stdout.strip()=="verified",good.stderr
    wrong=probe(helper,path,env,node,serial+1)
    assert wrong.returncode==1 and not wrong.stdout
    missing=probe(helper,path,env,2**32-2,serial)
    assert missing.returncode==1 and not missing.stdout
    terminate(producer)
    # Require the old identity to disappear from a fresh registry snapshot.
    end=time.monotonic()+3
    while time.monotonic()<end:
        result=probe(helper,path,env,node,serial)
        if result.returncode==1 and not result.stdout:
            break
        time.sleep(.05)
    else:
        pytest.fail("Removed node identity remained visible")


def test_no_protocol_fallback(isolated):
    helper,path,env,node,serial,_=isolated
    left,right=socket.socketpair()
    try:
        # A connected but silent socket must not cause a fallback to the
        # default PipeWire remote; the parent bounds the stalled protocol.
        try:
            result=subprocess.run([str(helper),str(left.fileno()),str(node),str(serial)],
                                  env=env,pass_fds=(left.fileno(),),capture_output=True,timeout=2)
        except subprocess.TimeoutExpired:
            pass  # subprocess.run kills and reaps the stalled child.
        else:
            assert result.returncode==1 and not result.stdout
    finally:
        left.close()
        right.close()
