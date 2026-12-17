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


def compile_helper(source,output,*,defines=()):
    flags=shlex.split(subprocess.check_output(
        ["pkg-config","--cflags","--libs","libpipewire-0.3"],text=True,timeout=10))
    subprocess.run(["cc","-Wall","-Wextra","-O2",*defines,str(ROOT/source),"-o",str(output),*flags],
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
def isolated(tmp_path,request):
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
    mode=getattr(request,"param",False)
    defines=("-DCVPLAY_TEST_MIDBATCH=1",) if mode=="midbatch" else ()
    compile_helper("native/pipewire_identity.c",helper,defines=defines)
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
            if mode=="midbatch":
                mode="changing"
            command=[str(source)]+(["--frames-"+mode] if mode in ("bgrx","padded","short","offset","bad-offset","bad-stride","changing","changing-fault",
                "fresh","stale","future","repeat-seq","repeat-pts","bad-header") else ["--frames"] if mode else [])
            producer=subprocess.Popen(command,env=env,stdout=source_log,stderr=subprocess.STDOUT)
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


def launch_capture(isolated,mode="--frame",*,stderr=subprocess.PIPE):
    helper,path,env,node,serial,_=isolated
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
        sock.settimeout(2)
        sock.connect(str(path))
        sock.settimeout(None)
        return subprocess.Popen([str(helper),str(sock.fileno()),str(node),str(serial),mode],
                                env=env,pass_fds=(sock.fileno(),),stdout=subprocess.PIPE,
                                stderr=stderr,text=True)


def capture_ports(isolated,consumer):
    _,_,env,node,_,_=isolated
    end=time.monotonic()+8
    while time.monotonic()<end and consumer.poll() is None:
        rows=json.loads(subprocess.check_output(["pw-dump"],env=env,timeout=2))
        sinks=[r["id"] for r in rows if r.get("type")=="PipeWire:Interface:Node" and
               r.get("info",{}).get("props",{}).get("node.name")=="cvplay-isolated-capture"]
        if len(sinks)==1:
            ports=[r for r in rows if r.get("type")=="PipeWire:Interface:Port"]
            def matching(owner,direction):
                return [r["id"] for r in ports if
                        str(r.get("info",{}).get("props",{}).get("node.id"))==str(owner)
                        and r.get("info",{}).get("direction")==direction]
            outputs,inputs=matching(node,"output"),matching(sinks[0],"input")
            if len(outputs)==len(inputs)==1:
                return outputs[0],inputs[0]
        time.sleep(.025)
    pytest.fail("Exact producer and capture ports were not registered")


def expected_digest(phase=0):
    value=14695981039346656037
    for y in range(240):
        for x in range(320):
            for channel in ((x+phase)&255,y&255,(x^y)&255):
                value=((value^channel)*1099511628211)&((1<<64)-1)
    return f"{value:016x}"


@pytest.mark.parametrize("isolated",[True],indirect=True)
def test_first_rgbx_frame(isolated):
    _,_,env,_,_,_=isolated
    consumer=launch_capture(isolated)
    try:
        output,input_=capture_ports(isolated,consumer)
        subprocess.run(["pw-link",str(output),str(input_)],env=env,check=True,timeout=5)
        stdout,stderr=consumer.communicate(timeout=10)
        assert consumer.returncode==0,(stdout,stderr)
        assert stdout.strip()==f"frame 320 240 {expected_digest()}"
    finally:
        terminate(consumer)
        consumer.communicate(timeout=3)


def test_frame_source_removed_before_capture(isolated):
    _,_,_,_,_,producer=isolated
    consumer=launch_capture(isolated)
    try:
        capture_ports(isolated,consumer)
        terminate(producer)
        stdout,stderr=consumer.communicate(timeout=5)
        assert consumer.returncode==1 and not stdout,(stdout,stderr)
    finally:
        terminate(consumer)
        consumer.communicate(timeout=3)


@pytest.mark.parametrize("isolated",["bgrx"],indirect=True)
def test_first_bgrx_frame_canonical_rgb_digest(isolated):
    _,_,env,_,_,_=isolated
    consumer=launch_capture(isolated,"--frame-bgrx")
    try:
        output,input_=capture_ports(isolated,consumer)
        subprocess.run(["pw-link",str(output),str(input_)],env=env,check=True,timeout=5)
        stdout,stderr=consumer.communicate(timeout=10)
        assert consumer.returncode==0,(stdout,stderr)
        assert stdout.strip()==f"frame 320 240 {expected_digest()}"
    finally:
        terminate(consumer)
        consumer.communicate(timeout=3)


@pytest.mark.parametrize("isolated",["padded"],indirect=True)
def test_padded_rgbx_frame_ignores_row_padding(isolated):
    _,_,env,_,_,_=isolated
    consumer=launch_capture(isolated,"--frame-padded")
    try:
        output,input_=capture_ports(isolated,consumer)
        subprocess.run(["pw-link",str(output),str(input_)],env=env,check=True,timeout=5)
        stdout,stderr=consumer.communicate(timeout=10)
        assert consumer.returncode==0,(stdout,stderr)
        assert stdout.strip()==f"frame 320 240 {expected_digest()}"
    finally:
        terminate(consumer)
        consumer.communicate(timeout=3)


@pytest.mark.parametrize("isolated",["short"],indirect=True)
def test_truncated_padded_chunk_refused(isolated):
    _,_,env,_,_,_=isolated
    consumer=launch_capture(isolated,"--frame-padded")
    try:
        output,input_=capture_ports(isolated,consumer)
        subprocess.run(["pw-link",str(output),str(input_)],env=env,check=True,timeout=5)
        stdout,stderr=consumer.communicate(timeout=10)
        assert consumer.returncode==1 and not stdout,(stdout,stderr)
    finally:
        terminate(consumer)
        consumer.communicate(timeout=3)


@pytest.mark.parametrize("isolated,valid",[("offset",True),("bad-offset",False),("bad-stride",False)],
                         indirect=["isolated"])
def test_nonzero_chunk_offset_and_invalid_metadata(isolated,valid):
    _,_,env,_,_,producer=isolated
    consumer=launch_capture(isolated,"--frame-offset")
    try:
        output,input_=capture_ports(isolated,consumer)
        subprocess.run(["pw-link",str(output),str(input_)],env=env,check=True,timeout=5)
        stdout,stderr=consumer.communicate(timeout=10)
        assert producer.poll() is None,"Producer failed before qualification"
        if valid:
            assert consumer.returncode==0,(stdout,stderr)
            assert stdout.strip()==f"frame 320 240 {expected_digest()}"
        else:
            assert consumer.returncode==1 and not stdout,(stdout,stderr)
    finally:
        terminate(consumer)
        consumer.communicate(timeout=3)


@pytest.mark.parametrize("isolated",["changing"],indirect=True)
def test_bounded_three_frame_acquisition(isolated):
    _,_,env,_,_,producer=isolated
    expected={f"frame 320 240 {expected_digest(phase)}" for phase in range(16)}
    consumer=launch_capture(isolated,"--frames-three")
    try:
        output,input_=capture_ports(isolated,consumer)
        subprocess.run(["pw-link",str(output),str(input_)],env=env,check=True,timeout=5)
        stdout,stderr=consumer.communicate(timeout=10)
        assert consumer.returncode==0,(stdout,stderr)
        lines=stdout.splitlines()
        assert len(lines)==3 and len(set(lines))==3,lines
        assert set(lines)<=expected,lines
        assert producer.poll() is None
    finally:
        terminate(consumer)
        consumer.communicate(timeout=3)


@pytest.mark.parametrize("isolated",["changing-fault"],indirect=True)
def test_incomplete_three_frame_batch_refuses_all_evidence(isolated):
    _,_,env,_,_,producer=isolated
    consumer=launch_capture(isolated,"--frames-three")
    try:
        output,input_=capture_ports(isolated,consumer)
        subprocess.run(["pw-link",str(output),str(input_)],env=env,check=True,timeout=5)
        stdout,stderr=consumer.communicate(timeout=10)
        assert consumer.returncode==1 and not stdout,(stdout,stderr)
        assert producer.poll() is None
    finally:
        terminate(consumer)
        consumer.communicate(timeout=3)


@pytest.mark.parametrize("isolated",["midbatch"],indirect=True)
@pytest.mark.parametrize("loss",["source","link"])
def test_midbatch_invalidation_after_admitted_frame(isolated,loss,tmp_path):
    _,_,env,_,_,producer=isolated
    log=tmp_path/"midbatch.log"
    marker=b"fixture: first frame admitted"
    with log.open("wb") as errors:
        consumer=launch_capture(isolated,"--frames-three-hold",stderr=errors)
        try:
            output,input_=capture_ports(isolated,consumer)
            subprocess.run(["pw-link",str(output),str(input_)],env=env,check=True,timeout=5)
            deadline=time.monotonic()+8
            while time.monotonic()<deadline and consumer.poll() is None:
                if marker in log.read_bytes():
                    break
                time.sleep(.025)
            assert marker in log.read_bytes(),log.read_text(errors="replace")
            assert consumer.poll() is None and producer.poll() is None
            if loss=="source":
                terminate(producer)
            else:
                subprocess.run(["pw-link","-d",str(output),str(input_)],
                               env=env,check=True,timeout=5)
            stdout,_=consumer.communicate(timeout=5)
            assert consumer.returncode==1 and not stdout,(stdout,log.read_text(errors="replace"))
            if loss=="link":
                assert producer.poll() is None
            assert log.read_bytes().count(marker)==1
        finally:
            terminate(consumer)
            consumer.communicate(timeout=3)


def test_midbatch_rendezvous_not_available_in_normal_build(tmp_path):
    helper=tmp_path/"normal-identity"
    compile_helper("native/pipewire_identity.c",helper)
    result=subprocess.run([str(helper),"3","1","1","--frames-three-hold"],
                          capture_output=True,timeout=5)
    assert result.returncode==2 and not result.stdout


@pytest.mark.parametrize("isolated,valid",[
    ("fresh",True),("stale",False),("future",False),("repeat-seq",False),
    ("repeat-pts",False),("bad-header",False)],indirect=["isolated"])
def test_timestamped_batch_freshness(isolated,valid):
    _,_,env,_,_,producer=isolated
    expected={f"frame 320 240 {expected_digest(phase)}" for phase in range(16)} if valid else set()
    consumer=launch_capture(isolated,"--frames-fresh")
    try:
        output,input_=capture_ports(isolated,consumer)
        subprocess.run(["pw-link",str(output),str(input_)],env=env,check=True,timeout=5)
        stdout,stderr=consumer.communicate(timeout=10)
        assert producer.poll() is None,"Timestamp producer failed before qualification"
        if valid:
            assert consumer.returncode==0,(stdout,stderr)
            lines=stdout.splitlines()
            assert len(lines)==3 and len(set(lines))==3 and set(lines)<=expected,lines
        else:
            assert consumer.returncode==1 and not stdout,(stdout,stderr)
    finally:
        terminate(consumer)
        consumer.communicate(timeout=3)
