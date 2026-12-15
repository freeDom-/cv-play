"""Experimental operator consent probe. No PipeWire connection or frame access."""
import asyncio
import math
import os
import sys

from .wayland_session import negotiate,uint


def refusal(code):
    return dict(schema=1,status="refused",code=code,stream=None,
                session_active=False,cleanup_confirmed=False,capture_tested=False,
                input_authorized=False,target_verified=False,backend_registered=False)


async def check(*,authorize=False,seconds=30.,stop=None):
    if authorize is not True:
        return refusal("authorization")
    if type(seconds) not in (int,float) or not 1<=seconds<=60 or not math.isfinite(seconds):
        raise ValueError("Invalid consent budget")
    if sys.platform!="linux":
        return refusal("platform")
    if not os.environ.get("WAYLAND_DISPLAY") or os.environ.get("XDG_SESSION_TYPE","") not in ("","wayland"):
        return refusal("session")
    address=os.environ.get("DBUS_SESSION_BUS_ADDRESS","")
    if not address.startswith("unix:") or ";" in address:
        return refusal("session_bus")
    try:
        from dbus_next.aio import MessageBus
        from .wayland_dbus import PortalTransport
    except ImportError:
        return refusal("dependency")
    bus=None
    transport=None
    result=refusal("connection")
    # No automatic service activation here. Require an already running portal.
    # wayland-check can explicitly activate it through read-only property calls.
    try:
        if stop is not None and stop.is_set():
            return refusal("cancelled")
        bus=MessageBus(bus_address=address)
        await asyncio.wait_for(bus.connect(),timeout=3.)
        transport=PortalTransport(bus)
        version=await asyncio.wait_for(transport.capability_version(),timeout=3.)
        if stop is not None and stop.is_set():
            result=refusal("cancelled")
        elif version is None:
            result=refusal("window_capture_unavailable")
        elif not uint(version) or version<3:
            result=refusal("portal_version")
        else:
            result=await negotiate(transport,authorize=True,version=version,
                                   seconds=seconds,stop=stop)
        if uint(version):
            result["portal_version"]=version
    except asyncio.TimeoutError:
        result=refusal("timeout")
    except Exception:
        result=refusal("transport_failure")
    finally:
        # Even if admission failed before negotiate took ownership, close the
        # dedicated client. Do not mask incomplete cleanup as success.
        if bus is not None:
            try:
                if transport is not None:
                    await asyncio.wait_for(transport.disconnect(),timeout=2.)
                else:
                    bus.disconnect()
                    await asyncio.wait_for(bus.wait_for_disconnect(),timeout=2.)
            except Exception:
                result.update(status="refused",code="cleanup_failure",stream=None,
                              session_active=None,cleanup_confirmed=False)
    return result


def run(*,authorize=False,seconds=30.):
    try:
        return asyncio.run(check(authorize=authorize,seconds=seconds))
    except KeyboardInterrupt:
        # Task cancellation attempts cleanup; no verified closure report is
        # available after a terminal interrupt. Never assert a closed session.
        row=refusal("cancelled")
        row["session_active"]=None
        return row
