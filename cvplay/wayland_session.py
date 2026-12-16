"""Experimental ScreenCast handshake contract; no live D-Bus transport.

One dedicated, cancellation-cooperative async transport is required. Its
request() must subscribe to the predicted Request.Response before calling the
method, verify the signal sender/interface, and return the method reply path
and response signal path separately. arm_session() subscribes to Session.Closed
and bus/portal owner loss before CreateSession; these latch transport.revoked.
disconnect() must release the dedicated connection and all subscriptions.
Close operations must be idempotent for already-closed or nonexistent
predicted handles; a mismatched handle is never used for cleanup.

The experimental frame-check transport may open an isolated PipeWire worker.
No input or backend registration. The session closes on every admitted exit.
"""
import asyncio
import math
import re
import secrets
from typing import Protocol

PREFIX="/org/freedesktop/portal/desktop"
WINDOW=2


class Transport(Protocol):
    sender: str
    revoked: asyncio.Event

    async def arm_session(self, path: str): ...
    async def request(self, method: str, args: tuple, expected: str) -> tuple: ...
    async def close_request(self, path: str): ...
    async def close_session(self, path: str): ...
    async def disconnect(self): ...


class Refused(Exception):
    """Only application-authored codes are exposed."""
    def __init__(self,code):
        super().__init__(code)
        self.code=code


def uint(value,maximum=2**32-1):
    return type(value) is int and 0<=value<=maximum


def stream_evidence(results,version):
    if type(results) is not dict or "restore_token" in results or "devices" in results:
        raise Refused("unexpected_grant")
    streams=results.get("streams")
    if type(streams) not in (tuple,list) or len(streams)!=1:
        raise Refused("stream_count")
    stream=streams[0]
    if type(stream) not in (tuple,list) or len(stream)!=2:
        raise Refused("stream_metadata")
    node,props=stream
    if not uint(node) or not node or type(props) is not dict:
        raise Refused("stream_metadata")
    if not uint(props.get("source_type")) or props["source_type"]!=WINDOW:
        raise Refused("source_type")
    size=props.get("size")
    if size is not None and (type(size) not in (tuple,list) or len(size)!=2 or
            not all(uint(n,2**31-1) and n>0 for n in size)):
        raise Refused("stream_metadata")
    serial=props.get("pipewire-serial")
    if (serial is not None and (not uint(serial,2**64-1) or not serial)) or (
            version>=6 and serial is None):
        raise Refused("stream_identity")
    # These are portal logical dimensions, not captured pixel dimensions.
    return dict(source_type="window",logical_size=list(size) if size is not None else None,
                serial_present=serial is not None)


async def negotiate(transport: Transport, *, authorize=False, version=0,
                    stop: asyncio.Event | None=None, seconds=30., remote_check=False, frame_check=False):
    """One bounded metadata-only attempt. Takes ownership only after admission.

    Transport awaitables must cooperate with cancellation; a future real
    adapter must also bound transport teardown independently. No arbitrary
    handle returned by a response is used for cleanup.
    """
    report=dict(schema=1,status="refused",code="authorization",stream=None,
                session_active=False,cleanup_confirmed=False,capture_tested=False,
                input_authorized=False,target_verified=False,backend_registered=False)
    if type(remote_check) is not bool or type(frame_check) is not bool or (remote_check and frame_check):
        raise ValueError("Invalid remote check option")
    if frame_check:
        report["fixture_frame"]=None
        report["synthetic_frame_verified"]=False
    if remote_check:
        report["remote_descriptor_verified"]=False
    if authorize is not True:
        return report
    if not uint(version) or version<(6 if frame_check else 3):
        report["code"]="portal_version"
        return report
    if (type(seconds) not in (int,float) or not 0<seconds<=60
            or not math.isfinite(seconds)):
        raise ValueError("Invalid handshake budget")
    sender=transport.sender
    if type(sender) is not str or re.fullmatch(r":[0-9]{1,10}\.[0-9]{1,10}",sender) is None:
        report["code"]="sender"
        return report
    owner=sender[1:].replace(".","_")
    token="cvplay_"+secrets.token_hex(16)
    session=f"{PREFIX}/session/{owner}/{token}"
    stop=stop if stop is not None else asyncio.Event()
    loop=asyncio.get_running_loop()
    deadline=loop.time()+seconds
    pending=None
    session_attempted=False
    cleanup_ok=True

    def check_stop():
        if stop.is_set():
            raise Refused("cancelled")
        if transport.revoked.is_set():
            raise Refused("revoked")
        if loop.time()>=deadline:
            raise Refused("timeout")

    async def race(operation,*args):
        check_stop()
        task=asyncio.create_task(operation(*args))
        stopped=asyncio.create_task(stop.wait())
        revoked=asyncio.create_task(transport.revoked.wait())
        tasks=(task,stopped,revoked)
        try:
            done,_=await asyncio.wait(tasks,timeout=max(0.,deadline-loop.time()),
                                      return_when=asyncio.FIRST_COMPLETED)
            # Stop/revocation win over a simultaneous successful response.
            check_stop()
            if task not in done:
                raise Refused("timeout")
            return task.result()
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)

    async def request(method,args,options):
        nonlocal pending
        handle_token="cvplay_"+secrets.token_hex(16)
        pending=f"{PREFIX}/request/{owner}/{handle_token}"
        response=await race(transport.request,method,
                            (*args,{**options,"handle_token":handle_token}),pending)
        if (type(response) is not tuple or len(response)!=4 or
                response[0]!=pending or response[1]!=pending or
                not uint(response[2]) or type(response[3]) is not dict):
            raise Refused("request_correlation")
        pending=None
        if response[2]!=0:
            raise Refused("denied" if response[2]==1 else "portal_failure")
        check_stop()
        if "restore_token" in response[3] or "devices" in response[3]:
            raise Refused("unexpected_grant")
        return response[3]

    async def cleanup(operation,*args):
        nonlocal cleanup_ok
        try:
            await asyncio.wait_for(operation(*args),timeout=1.)
        except Exception:
            cleanup_ok=False

    try:
        check_stop()
        await race(transport.arm_session,session)
        session_attempted=True
        created=await request("CreateSession",(),{"session_handle_token":token})
        if created.get("session_handle")!=session:
            raise Refused("session_correlation")
        options={"types":WINDOW,"multiple":False}
        if version>=4:
            options["persist_mode"]=0
        await request("SelectSources",(session,),options)
        started=await request("Start",(session,""),{})
        evidence=stream_evidence(started,version)
        check_stop()
        if frame_check:
            node,props=started["streams"][0]
            frame=await race(transport.probe_frame,session,node,props["pipewire-serial"])
            if (type(frame) is not dict or set(frame)!={"width","height","checksum"} or
                    frame["width"]!=320 or frame["height"]!=240 or
                    type(frame["checksum"]) is not str or re.fullmatch(r"[0-9a-f]{16}",frame["checksum"]) is None):
                raise Refused("frame_evidence")
            check_stop()
            report["fixture_frame"]=dict(frame)
            report["synthetic_frame_verified"]=True
        if remote_check:
            if await race(transport.probe_remote,session) is not True:
                raise Refused("remote_descriptor")
            check_stop()
            report["remote_descriptor_verified"]=True
        report.update(status="negotiated",code="fixture_frame_only" if frame_check else
                      "remote_descriptor_only" if remote_check else "metadata_only",stream=evidence)
    except Refused as exc:
        report.update(status="refused",code=exc.code,stream=None)
    except Exception:
        report.update(status="refused",code="transport_failure",stream=None)
    finally:
        if pending is not None:
            await cleanup(transport.close_request,pending)
        if session_attempted:
            await cleanup(transport.close_session,session)
        await cleanup(transport.disconnect)
        report["cleanup_confirmed"]=cleanup_ok
        if not cleanup_ok:
            report.update(status="refused",code="cleanup_failure",stream=None,session_active=None)
        if remote_check and report["status"]!="negotiated":
            report["remote_descriptor_verified"]=False
        if frame_check and report["status"]!="negotiated":
            report.update(fixture_frame=None,synthetic_frame_verified=False)
    return report
