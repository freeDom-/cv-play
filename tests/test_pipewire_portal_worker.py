"""End-to-end fake portal + real PipeWire only on a private CI bus."""
import asyncio
import os
import socket
import subprocess
import sys

import pytest

from test_pipewire_identity import isolated,capture_ports,expected_digest,terminate

pytestmark=pytest.mark.skipif(sys.platform!="linux" or os.environ.get("CVPLAY_PIPEWIRE_TEST")!="1",
                            reason="requires explicitly isolated PipeWire qualification")


async def exercise(isolated,mode):
    from dbus_next import Message,MessageType,Variant
    from dbus_next.aio import MessageBus
    from dbus_next.constants import NameFlag,RequestNameReply
    from cvplay.wayland_dbus import DEST,SC,REQUEST,SESSION
    from cvplay.wayland_session import PREFIX,negotiate
    from cvplay.wayland_worker import FrameProbeTransport

    helper,path,env,node,serial,producer=isolated
    address=os.environ["DBUS_SESSION_BUS_ADDRESS"]
    assert address.startswith("unix:") and ";" not in address
    service=await MessageBus(bus_address=address,negotiate_unix_fd=True).connect()
    client=None
    task=None
    sends=[]
    calls=[]
    session=None
    try:
        assert await service.request_name(DEST,NameFlag.DO_NOT_QUEUE)==RequestNameReply.PRIMARY_OWNER
        client=await MessageBus(bus_address=address,negotiate_unix_fd=True).connect()
        transport=FrameProbeTransport(client,helper,env)

        async def send_remote(msg):
            with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
                sock.settimeout(2)
                sock.connect(str(path))
                sock.settimeout(None)
                await service.send(Message.new_method_return(msg,"h",[0],unix_fds=[sock.fileno()]))

        def handler(msg):
            nonlocal session
            if msg.message_type!=MessageType.METHOD_CALL:
                return
            if msg.interface==SESSION and msg.member=="Close":
                assert msg.path==session
                calls.append("Close")
                return Message.new_method_return(msg)
            if msg.path!=PREFIX or msg.interface!=SC:
                return
            calls.append(msg.member)
            if msg.member=="OpenPipeWireRemote":
                assert msg.signature=="oa{sv}" and msg.body==[session,{}]
                sends.append(asyncio.create_task(send_remote(msg)))
                return True
            options={k:v.value for k,v in msg.body[-1].items()}
            owner=msg.sender[1:].replace(".","_")
            request=f"{PREFIX}/request/{owner}/{options['handle_token']}"
            results={}
            if msg.member=="CreateSession":
                session=f"{PREFIX}/session/{owner}/{options['session_handle_token']}"
                results={"session_handle":Variant("s",session)}
            elif msg.member=="SelectSources":
                assert msg.body[0]==session and options["types"]==2
                assert options["multiple"] is False and options["persist_mode"]==0
            elif msg.member=="Start":
                assert msg.body[:2]==[session,""]
                results={"streams":Variant("a(ua{sv})",[[node,{
                    "source_type":Variant("u",2),"size":Variant("(ii)",[320,240]),
                    "pipewire-serial":Variant("t",serial+(mode=="wrong_serial"))}]])}
            else:
                return Message.new_error(msg,"org.freedesktop.DBus.Error.UnknownMethod","Unsupported")
            service.send(Message.new_signal(request,REQUEST,"Response","ua{sv}",[0,results]))
            return Message.new_method_return(msg,"o",[request])

        service.add_message_handler(handler)
        stop=asyncio.Event()
        task=asyncio.create_task(negotiate(transport,authorize=True,version=6,
                                           seconds=6 if mode=="timeout" else 15,stop=stop,frame_check=True))
        if mode!="wrong_serial":
            async def wait_worker():
                while transport.worker is None and not task.done():
                    await asyncio.sleep(.01)
                assert transport.worker is not None
            await asyncio.wait_for(wait_worker(),timeout=5)
            # A stalled worker must be killed by the handshake deadline even
            # if no frame/link arrives. Do not spend the timeout waiting on
            # fixture port discovery in that case.
            if mode!="timeout":
                output,input_=await asyncio.to_thread(capture_ports,isolated,transport.worker)
            if mode=="success":
                await asyncio.to_thread(subprocess.run,["pw-link",str(output),str(input_)],
                                        env=env,check=True,timeout=5)
            elif mode=="cancel":
                stop.set()
            elif mode=="revoked":
                await service.send(Message.new_signal(session,SESSION,"Closed","a{sv}",[{}]))
            elif mode=="source_lost":
                # Remove the exact producer after worker registration, before
                # any link or frame can be admitted.
                await asyncio.to_thread(terminate,producer)
        row=await asyncio.wait_for(task,timeout=17)
        assert row["cleanup_confirmed"] and row["session_active"] is False,row
        assert not row["capture_tested"] and not row["input_authorized"]
        assert not row["backend_registered"] and not row["target_verified"]
        assert transport.remote_fd is None
        assert transport.worker is not None and transport.worker.poll() is not None
        assert transport.worker.stdout.closed
        assert calls==["CreateSession","SelectSources","Start","OpenPipeWireRemote","Close"]
        if mode=="success":
            assert row["status"]=="negotiated" and row["synthetic_frame_verified"],row
            assert row["fixture_frame"]==dict(width=320,height=240,checksum=expected_digest())
        else:
            assert row["status"]=="refused" and not row["synthetic_frame_verified"],row
            assert row["fixture_frame"] is None
            assert row["code"]=={"cancel":"cancelled","revoked":"revoked","timeout":"timeout",
                                 "wrong_serial":"transport_failure","source_lost":"transport_failure"}[mode],row
        await asyncio.gather(*sends)
    finally:
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)
        for t in sends:
            if not t.done():
                t.cancel()
        await asyncio.gather(*sends,return_exceptions=True)
        for bus in (client,service):
            if bus is not None:
                if bus.connected:
                    bus.disconnect()
                await asyncio.wait_for(bus.wait_for_disconnect(),timeout=2)


@pytest.mark.parametrize("isolated",[True],indirect=True)
@pytest.mark.parametrize("mode",["success","cancel","revoked","wrong_serial","timeout","source_lost"])
def test_portal_descriptor_to_frame_worker(isolated,mode):
    asyncio.run(exercise(isolated,mode))
