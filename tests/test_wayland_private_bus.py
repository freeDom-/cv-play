"""Only run on an explicitly isolated dbus-run-session test bus."""
import asyncio
import os
import sys

import pytest

pytestmark=pytest.mark.skipif(sys.platform!="linux" or os.environ.get("CVPLAY_PRIVATE_BUS_TEST")!="1",
    reason="requires explicitly isolated dbus-run-session and optional dbus-next")


async def exercise(mode):
    from dbus_next import Message,MessageType,Variant
    from dbus_next.aio import MessageBus
    from cvplay.wayland_dbus import PortalTransport,DEST,SC,REQUEST,SESSION
    from cvplay.wayland_session import PREFIX,negotiate
    from cvplay.wayland_consent import check as consent_check
    operator=mode.startswith("operator_")

    # All three connections are on the disposable CI bus, never the desktop bus.
    address=os.environ["DBUS_SESSION_BUS_ADDRESS"]
    assert address.startswith("unix:") and ";" not in address
    service=await MessageBus(bus_address=address).connect()
    client=attacker=None
    tasks=set()
    calls=[]
    session=None
    entered=asyncio.Event()
    release=asyncio.Event()
    try:
        # Never replace an existing portal owner.
        from dbus_next.constants import NameFlag,RequestNameReply
        assert await service.request_name(DEST,NameFlag.DO_NOT_QUEUE)==RequestNameReply.PRIMARY_OWNER
        attacker=await MessageBus(bus_address=address).connect()
        transport=None
        if not operator:
            client=await MessageBus(bus_address=address).connect()
            transport=PortalTransport(client)

        def handler(msg):
            nonlocal session
            if msg.message_type!=MessageType.METHOD_CALL:
                return
            if msg.interface in (REQUEST,SESSION) and msg.member=="Close":
                calls.append((msg.interface,msg.path))
                return Message.new_method_return(msg)
            if (msg.path==PREFIX and msg.interface=="org.freedesktop.DBus.Properties" and
                    msg.member=="Get"):
                assert operator and msg.signature=="ss" and msg.body[0]==SC
                name=msg.body[1]
                assert name in ("version","AvailableSourceTypes")
                calls.append(("property",name))
                value=(2 if mode=="operator_old" else 6) if name=="version" else (1 if mode=="operator_monitor" else 3)
                signature="i" if mode=="operator_bad" else "u"
                return Message.new_method_return(msg,"v",[Variant(signature,value)])
            if msg.path!=PREFIX or msg.interface!=SC:
                return
            calls.append((msg.member,msg.signature))
            opts={k:v.value for k,v in msg.body[-1].items()}
            owner=msg.sender[1:].replace(".","_")
            path=f"{PREFIX}/request/{owner}/{opts['handle_token']}"
            results={}
            if msg.member=="CreateSession":
                assert msg.signature=="a{sv}"
                session=f"{PREFIX}/session/{owner}/{opts['session_handle_token']}"
                results={"session_handle":Variant("s",session)}
            elif msg.member=="SelectSources":
                assert msg.signature=="oa{sv}" and msg.body[0]==session
                assert opts["types"]==2 and opts["multiple"] is False and opts["persist_mode"]==0
            elif msg.member=="Start":
                assert msg.signature=="osa{sv}" and msg.body[:2]==[session,""]
                results={"streams":Variant("a(ua{sv})",[[7,{
                    "source_type":Variant("i" if mode=="wrong_type" else "u",2),"size":Variant("(ii)",[640,480]),
                    "pipewire-serial":Variant("t",123)}]])}
            else:
                return Message.new_error(msg,"org.freedesktop.DBus.Error.UnknownMethod","Unsupported")
            if msg.member=="Start" and mode in ("cancel","owner_loss","closed","spoof"):
                async def later():
                    # Send a forged unicast signal that bypasses match-rule
                    # filtering, but must be rejected by sender verification.
                    if mode=="spoof":
                        await attacker.send(Message(destination=msg.sender,path=path,
                            interface=REQUEST,member="Response",message_type=MessageType.SIGNAL,
                            signature="ua{sv}",body=[0,results]))
                    entered.set()
                    await release.wait()
                    await service.send(Message.new_signal(path,REQUEST,"Response","ua{sv}",[0,results]))
                task=asyncio.create_task(later())
                tasks.add(task)
            else:
                # Deliberately queue the response before the method return.
                service.send(Message.new_signal(path,REQUEST,"Response","ua{sv}",[0,results]))
            return Message.new_method_return(msg,"o",[path])

        service.add_message_handler(handler)
        stop=asyncio.Event()
        if operator:
            row=await asyncio.wait_for(consent_check(authorize=True,seconds=5,stop=stop),timeout=15)
            assert row["input_authorized"] is False and row["capture_tested"] is False
            assert row["target_verified"] is False and row["backend_registered"] is False
            if mode=="operator_success":
                assert row["status"]=="negotiated" and row["portal_version"]==6,row
                assert row["cleanup_confirmed"] and row["session_active"] is False,row
                assert calls[:2]==[("property","version"),("property","AvailableSourceTypes")]
                assert [c[0] for c in calls[2:]]==["CreateSession","SelectSources","Start",SESSION]
                assert calls[-1]==(SESSION,session)
            else:
                code={"operator_old":"portal_version","operator_monitor":"window_capture_unavailable",
                      "operator_bad":"transport_failure"}[mode]
                assert row["status"]=="refused" and row["code"]==code,row
                assert all(c[0]=="property" for c in calls) and session is None
            return
        task=asyncio.create_task(negotiate(transport,authorize=True,version=6,stop=stop,seconds=5))
        if mode not in ("success","wrong_type"):
            await asyncio.wait_for(entered.wait(),timeout=3)
            if mode=="cancel":
                stop.set()
            elif mode=="owner_loss":
                await service.release_name(DEST)
            elif mode=="closed":
                await service.send(Message.new_signal(session,SESSION,"Closed","a{sv}",[{}]))
            elif mode=="spoof":
                # A round trip to the client bus does not prove signal
                # processing order; give the loop a chance to process it.
                await asyncio.sleep(.05)
                assert not task.done(),"Forged signal completed the handshake"
                assert transport.response is not None and not transport.response.done()
                release.set()
        row=await asyncio.wait_for(task,timeout=8)
        assert row["capture_tested"] is False and row["input_authorized"] is False
        assert row["cleanup_confirmed"] and row["session_active"] is False,row
        assert transport.closed
        if mode in ("success","spoof"):
            assert row["status"]=="negotiated",row
            assert row["stream"]==dict(source_type="window",logical_size=[640,480],serial_present=True)
        elif mode=="wrong_type":
            assert row["status"]=="refused" and row["code"]=="transport_failure",row
            assert row["stream"] is None
        else:
            assert row["status"]=="refused" and row["stream"] is None,row
            assert row["code"]==("cancelled" if mode=="cancel" else "revoked"),row
            assert any(interface==REQUEST for interface,_ in calls)
        assert (SESSION,session) in calls
        assert [c[0] for c in calls[:3]]==["CreateSession","SelectSources","Start"]
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)
        for bus in (client,attacker,service):
            if bus is not None:
                if bus.connected:
                    bus.disconnect()
                await asyncio.wait_for(bus.wait_for_disconnect(),timeout=2)


@pytest.mark.parametrize("mode",["success","cancel","owner_loss","closed","spoof","wrong_type"])
def test_private_portal_handshake(mode):
    asyncio.run(exercise(mode))


@pytest.mark.parametrize("mode",["operator_success","operator_old","operator_monitor","operator_bad"])
def test_private_operator_consent(mode,monkeypatch):
    monkeypatch.setenv("WAYLAND_DISPLAY","isolated-test-fixture")
    monkeypatch.setenv("XDG_SESSION_TYPE","wayland")
    asyncio.run(exercise(mode))
