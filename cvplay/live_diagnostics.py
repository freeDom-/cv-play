"""Versioned, bounded Live Play diagnostics without exception payloads or secrets."""
import re
import sys
import platform
import math
import os
from pathlib import Path
from . import __version__

SCHEMA_VERSION=2
# Only exact, application-authored messages may leave the exception boundary.
KNOWN={
    "Local native X11 display is required":("x11_display","A local X11 display is required; Wayland and remote displays are unsupported."),
    "Unsupported X11 desktop composition or screen configuration":("x11_configuration","The initial X11 backend requires one uncomposited X screen."),
    "X11 target must be a visible direct root-child window":("x11_target","The initial X11 backend requires a directly mapped visible root-child window."),
    "X11 target must be a visible client window":("x11_target","The selected X11 client is not visible."),
    "Cannot verify X11 managed client list":("x11_target","Cannot verify the bounded EWMH client list."),
    "Cannot verify X11 managed client frame":("x11_target","The selected client is not directly mapped or within a verified single EWMH frame."),
    "X11 XTEST input extension is unavailable":("x11_xtest","The X server does not provide XTEST."),
    "Unsupported X11 capture pixel format":("x11_format","The X server capture pixel format is unsupported."),
    "Unsupported X11 keyboard mapping":("x11_keyboard","The selected key mapping is unsupported."),
    "X11 server rejected a request":("input_rejected","The X server rejected a request."),
    "Native capture is suspect blank; use capture-only preview and verify the target":("capture_blank","Capture appears blank or near-uniform. Use capture-only preview and verify the target."),
    "Cannot verify client capture obstruction":("capture_obstruction_unknown","Cannot verify that the authorized client is unobstructed."),
    "Client capture area may be obstructed":("capture_obstructed","Client area may be obstructed. Uncover the authorized window."),
    "Authorized game is not the visible foreground window":("focus_lost","The authorized game is no longer the visible foreground window."),
    "Authorized window identity changed":("identity_changed","The selected window identity changed. Select and authorize it again."),
    "X11 root geometry changed during capture":("geometry_changed","The X11 desktop dimensions changed during capture."),
    "X11 root geometry changed since observation":("geometry_changed","The X11 desktop dimensions changed since observation."),
    "Client geometry changed during capture":("geometry_changed","The client geometry changed during capture."),
    "Client geometry changed since observation":("geometry_changed","The client geometry changed since observation."),
    "Client area is not entirely within the virtual desktop":("geometry_offscreen","Move the whole game client onto the visible desktop."),
    "Cannot determine client area":("geometry_unavailable","Cannot determine the authorized client area."),
    "Per-monitor DPI awareness unavailable":("dpi_unavailable","Per-monitor DPI awareness is unavailable."),
    "Windows rejected input event (SendInput)":("input_rejected","Windows rejected the input event. Check focus and process permissions; do not bypass input protection."),
    "Native observation is stale before dispatch":("stale_capture","The native observation expired before dispatch."),
    "Physical modifier held; stopping":("physical_modifier","A physical modifier is held; release it before restarting."),
    "Key already held; stopping":("physical_key","An authorized key is already held."),
    "Mouse button already held; stopping":("physical_button","A mouse button is already held."),
    "Pointer target is not in the authorized game":("pointer_target","The pointer target is outside the authorized game."),
    "Cursor or pointer target changed during mouse action":("pointer_changed","Cursor or target changed during the mouse action."),
    "Pointer target changed":("pointer_changed","The pointer target changed."),
    "Another cv-play input session is active":("input_busy","Another native input session is active."),
    "F12 stop requested":("stopped","F12 emergency stop requested."),
    "External stop requested":("stopped","External stop requested."),
    "Input session stopped":("stopped","Input session stopped."),
    "Recorded proposal cancelled or stale before dispatch":("stale_or_cancelled","The recorded proposal was stale or cancelled before dispatch."),
    "Reasoning callback still running; no input authority":("reasoning_timeout","The reasoning worker did not finish within its shutdown budget."),
    "Live Play recording quota would be exceeded; reduce episode count or review storage":("recording_admission_quota","Live Play recording quota would be exceeded; reduce episode count or review storage."),
    "Insufficient free space for Live Play recording budget and reserve":("recording_admission_space","Insufficient free space for the recording budget and reserve."),
    "Cannot verify Live Play storage":("recording_admission_unknown","Cannot verify Live Play storage."),
    "Cannot verify Live Play storage: Profile recording inventory entry limit exceeded":("recording_admission_inventory","Profile recording inventory entry limit exceeded."),
    "Cannot verify Live Play storage: Unsupported profile recording member":("recording_admission_member","Unsupported profile recording member."),
    "Cannot verify Live Play storage: Profile recording path collision":("recording_admission_member","Profile recording path collision."),
    "Session recording quota exceeded":("recording_quota","Session recording quota exceeded."),
    "Cannot restore thread DPI awareness":("dpi_cleanup","Thread DPI restoration failed."),
}


def build_revision(root=None):
    """Best-effort source revision, never execute a command or log paths."""
    supplied=os.environ.get("CV_PLAY_BUILD_REVISION","")
    if re.fullmatch(r"[0-9a-f]{7,64}",supplied):
        return supplied
    git=(Path(root) if root is not None else Path(__file__).resolve().parent.parent)/".git"
    try:
        if not git.is_dir() or git.is_symlink():
            return None
        def read(path,limit):
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(git.resolve()):
                return ""
            with path.open("rb") as handle:
                value=handle.read(limit+1)
            return value.decode("ascii") if len(value)<=limit else ""
        head=read(git/"HEAD",512).strip()
        if head.startswith("ref: "):
            ref=head[5:]
            if not re.fullmatch(r"refs/heads/[A-Za-z0-9._/-]+",ref) or any(part in ("", ".", "..") for part in ref.split("/")):
                return None
            head=read(git/ref,512).strip()
            if not head:
                for line in read(git/"packed-refs",131072).splitlines():
                    parts=line.split()
                    if len(parts)==2 and parts[1]==ref:
                        head=parts[0]
                        break
        return head if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})",head) else None
    except (OSError,UnicodeError,RuntimeError,ValueError):
        return None


def context(*,environment,workflow,mode,network_authorized,window=None,model=None):
    if workflow not in ("dashboard","cli") or mode not in ("preview","play","model","explore","hybrid","continuous","learn","evaluate"):
        raise ValueError("Invalid live diagnostic context")
    row=dict(schema_version=SCHEMA_VERSION,app_version=__version__,build_revision=build_revision(),
             python=platform.python_version(),platform=sys.platform,environment=environment,
             workflow=workflow,mode=mode,network_authorized=network_authorized)
    if window is not None:
        row["target_window"]=window
    if model is not None:
        # Never serialize endpoint URLs, credentials, raw provider output or model IDs.
        from .models import REASONING_EFFORTS,REASONING_BACKENDS,STRUCTURED_MODES
        effort=getattr(model,"reasoning_effort","auto")
        backend=getattr(model,"reasoning_backend","auto")
        def bounded(name,limit):
            value=getattr(model,name,None)
            return value if type(value) in (int,float) and math.isfinite(value) and 0<value<=limit else None
        row["reasoning_config"]=dict(effort=effort if type(effort) is str and effort in REASONING_EFFORTS else "unknown",
            backend=backend if type(backend) is str and backend in REASONING_BACKENDS else "unknown",
            max_requests=bounded("max_calls",10000),timeout=bounded("timeout",300),deadline=bounded("deadline",600),
            retries=getattr(model,"retries",None) if type(getattr(model,"retries",None)) is int and 0<=model.retries<=10 else None,
            max_tokens=bounded("max_tokens",32768),
            adaptive_tokens=getattr(model,"adaptive_tokens",None) if type(getattr(model,"adaptive_tokens",None)) is bool else None,
            structured_mode=getattr(model,"structured_json_mode",None) if getattr(model,"structured_json_mode",None) in STRUCTURED_MODES else None)
    return row


def failure(exc,stage="live_setup"):
    from .models import ModelRequestError, MODEL_ERROR_KINDS
    from .storage import RecordingWriteError, storage_full
    primary=exc
    if isinstance(exc.__cause__,ModelRequestError):
        primary=exc.__cause__
    if isinstance(primary,ModelRequestError):
        status=primary.status if type(primary.status) is int and 100<=primary.status<=599 else None
        code,message="model_request","Model request failed"+(f" (HTTP {status})" if status else "")
    elif isinstance(primary,RecordingWriteError):
        code,message=("recording_disk_full","Recording storage is full; the session was stopped.") if primary.disk_full else ("recording_write_failed","Recording write failed; the session was stopped.")
    elif storage_full(primary):
        code,message="storage_full","Storage is full; the operation was stopped."
    else:
        code,message=KNOWN.get(str(primary),("unexpected_failure","Live operation failed. See the stage and diagnostic code."))
    frames=[]
    tb=exc.__traceback__
    while tb is not None:
        module=tb.tb_frame.f_globals.get("__name__","")
        name=tb.tb_frame.f_code.co_name
        if re.fullmatch(r"cvplay(?:\.[a-zA-Z0-9_]+)+",module) and re.fullmatch(r"[a-zA-Z0-9_<>]{1,80}",name):
            frames.append(dict(module=module,function=name,line=tb.tb_lineno))
        tb=tb.tb_next
    row=dict(error_type=type(exc).__name__,error_code=code,diagnostic=message,
             stage=stage,traceback_frames=frames[-12:])
    if isinstance(primary,ModelRequestError):
        kind=primary.kind if type(primary.kind) is str and primary.kind in MODEL_ERROR_KINDS else "unknown"
        row.update(model_error_kind=kind,http_status=status)
        hints={"timeout":"Model transport timed out","deadline":"Model request exceeded its deadline",
               "connection":"Could not connect to the model endpoint","tls":"Model TLS verification failed",
               "incomplete_response":"Model response ended early","budget":"Model request budget exhausted",
               "completion_envelope":"Invalid model completion envelope","completion_refused":"Model refused or returned a tool call",
               "completion_truncated":"Model completion truncated","invalid_json":"Invalid or ambiguous model JSON",
               "action_validation":"Model action failed validation","response_size":"Model response exceeded size limit",
               "cancelled":"Model request cancelled"}
        if kind in hints:
            row["diagnostic"]=hints[kind]
    if isinstance(primary,RecordingWriteError):
        row.update(session=primary.session,recording_operation=primary.operation,
                   recording_complete=False,terminal_record_written=False)
    from .hybrid import DispatchInterrupted
    if isinstance(exc,DispatchInterrupted):
        row["dispatch_refusal"]=exc.reason
        if exc.reason=="deadline":
            row["diagnostic"]="Session deadline elapsed before dispatch; no input was sent for the recorded request."
        elif exc.reason=="cancelled":
            row["diagnostic"]="Session stopped before dispatch; no input was sent for the recorded request."
    details=getattr(exc,"_cvplay_live_progress",None)
    if isinstance(details,dict):
        row.update(details)
    return row


def record_failure(recording,exc,*,stage,context=None,capture=None,dispatch=None,model=None):
    row=failure(exc,stage)
    row.update(schema_version=SCHEMA_VERSION,session=recording.id,recording_complete=False,
               stop="interrupted" if isinstance(exc,InterruptedError) else "error",
               native_delivery_verified=False,game_learning_verified=False)
    from .models import OpenAIModel
    from .hybrid import DispatchInterrupted
    if isinstance(exc,DispatchInterrupted) and exc.reason=="deadline":
        row["stop"]="deadline before dispatch"
    if model is None:
        row.update(http_requests=0,model_decisions=0)
    if isinstance(model,OpenAIModel):
        row.update(http_requests=model.calls,model_decisions=model.decisions,model_telemetry=model.telemetry())
    if context is not None:
        row["context"]=context
    if capture is not None:
        row["capture"]=capture
    if dispatch is not None:
        row["last_native_dispatch"]=dispatch
    try:
        row["terminal_record_written"]=True
        recording.event("session_error",**row)
    except Exception:
        row["terminal_record_written"]=False
    exc._cvplay_session_failure=row
    return row
