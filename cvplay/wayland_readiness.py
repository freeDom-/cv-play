"""Wayland feasibility probe only; never creates a portal session or grants input.

Uses fixed D-Bus property reads on the current session bus. Portal service
activation may occur. No remote desktop methods, PipeWire stream, or X11 fallback.
"""
import os
import re
import shutil
import subprocess
import sys
import time

DEST="org.freedesktop.portal.Desktop"
OBJECT="/org/freedesktop/portal/desktop"
FIELDS=(
    ("screencast_version","ScreenCast","version"),
    ("source_types","ScreenCast","AvailableSourceTypes"),
    ("cursor_modes","ScreenCast","AvailableCursorModes"),
    ("remote_desktop_version","RemoteDesktop","version"),
    ("device_types","RemoteDesktop","AvailableDeviceTypes"),
)
TOTAL_SECONDS=5.0
UINT32=re.compile(r"\(<uint32 ([0-9]{1,10})>,\)")


def _read(tool,interface,prop,deadline):
    remaining=deadline-time.monotonic()
    if remaining<=0:
        return None,"timeout"
    command=[tool,"call","--session","--dest",DEST,"--object-path",OBJECT,
             "--method","org.freedesktop.DBus.Properties.Get","--timeout","2",
             "org.freedesktop.portal."+interface,prop]
    try:
        result=subprocess.run(command,capture_output=True,text=True,encoding="utf-8",
                              errors="replace",timeout=remaining,check=False)
    except subprocess.TimeoutExpired:
        return None,"timeout"
    except (OSError,ValueError):
        return None,"unavailable"
    if result.returncode!=0:
        return None,"unavailable"
    match=UINT32.fullmatch(result.stdout.strip()) if len(result.stdout)<=128 else None
    if match is None or int(match[1])>2**32-1:
        return None,"invalid_response"
    return int(match[1]),"reported"


def _has(value,mask):
    return value is not None and value & mask == mask


def _report(code,fields=None,states=None):
    fields=fields or {name:None for name,_,_ in FIELDS}
    states=states or {name:"not_checked" for name,_,_ in FIELDS}
    sc,rd=fields["screencast_version"],fields["remote_desktop_version"]
    source,devices=fields["source_types"],fields["device_types"]
    return dict(schema=1,backend="linux-wayland",code=code,backend_registered=False,
                ready=False,portal_properties=fields,property_status=states,
                advertised=dict(window_capture=bool(sc and _has(source,2)),
                                monitor_capture=bool(sc and _has(source,1)),
                                keyboard=bool(rd and _has(devices,1)),
                                pointer=bool(rd and _has(devices,2)),
                                eis_version_candidate=bool(rd and rd>=2)),
                session_created=False,consent_requested=False,permission_granted=False,
                capture_tested=False,input_tested=False,target_verified=False,
                input_authorized=False)


def check():
    if sys.platform!="linux":
        return _report("platform")
    # Environment is a hint, not proof of compositor identity or authorization.
    if not os.environ.get("WAYLAND_DISPLAY") or os.environ.get("XDG_SESSION_TYPE","") not in ("","wayland"):
        return _report("session")
    # Do not autolaunch a session bus or follow a TCP/alternate-bus fallback.
    address=os.environ.get("DBUS_SESSION_BUS_ADDRESS","")
    if not address.startswith("unix:") or ";" in address:
        return _report("session_bus")
    tool=shutil.which("gdbus")
    if tool is None:
        return _report("dependency")
    fields={}
    states={}
    deadline=time.monotonic()+TOTAL_SECONDS
    for name,interface,prop in FIELDS:
        fields[name],states[name]=_read(tool,interface,prop,deadline)
    if "timeout" in states.values():
        code="timeout"
    elif all(state=="reported" for state in states.values()):
        code="reported"
    elif any(state=="reported" for state in states.values()):
        code="partial"
    else:
        code="unavailable"
    return _report(code,fields,states)
