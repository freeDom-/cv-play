"""Experimental local X11 adapter; no Wayland, remote or compositor fallback.

Scope: a single uncomposited X screen, direct root-child clients or one
verified EWMH-managed reparenting frame. X11 peers are trusted; this is not a security boundary against other
clients of the display. Use an isolated Xvfb for unattended fixture tests.
"""
from dataclasses import replace
import os
from pathlib import Path
import re
import socket
import sys
import threading
import time

from PIL import Image
from Xlib import X, XK, Xatom, display, error
from Xlib.ext import xtest

from .actions import ActionCapabilities
from .capture_quality import capture_quality
from .capture_region import validate_region, region_geometry, region_point
from .core import Action, Observation, Outcome
from .integration import stop_requested

MAX_WINDOWS=256
MAX_PIXELS=8_388_608
SPECIAL={"up":"Up","down":"Down","left":"Left","right":"Right","enter":"Return",
         "escape":"Escape","tab":"Tab",**{f"f{i}":f"F{i}" for i in range(1,13)}}
MODIFIERS=X.ShiftMask|X.ControlMask|X.Mod1Mask|X.Mod3Mask|X.Mod4Mask|X.Mod5Mask
BUTTON_MASK=X.Button1Mask|X.Button2Mask|X.Button3Mask|X.Button4Mask|X.Button5Mask


def local_display():
    name=os.environ.get("DISPLAY","")
    match=re.fullmatch(r":([0-9]{1,5})(?:\.0)?",name)
    if (sys.platform!="linux" or not match or os.environ.get("WAYLAND_DISPLAY")
            or os.environ.get("XDG_SESSION_TYPE","") not in ("","x11")):
        raise RuntimeError("Local native X11 display is required")
    return f":{int(match.group(1))}"


def available():
    try:
        local_display()
        return True
    except RuntimeError:
        return False


def xid(value):
    return getattr(value,"id",value)


def _require_uncomposited(connection):
    if (connection.screen_count()!=1 or connection.query_extension("XWAYLAND") is not None
            or xid(connection.get_selection_owner(connection.intern_atom("_NET_WM_CM_S0")))!=X.NONE):
        raise RuntimeError("Unsupported X11 desktop composition or screen configuration")


def _connect(name=None):
    connection=display.Display(local_display() if name is None else name)
    try:
        _require_uncomposited(connection)
        if not connection.has_extension("XTEST"):
            raise RuntimeError("X11 XTEST input extension is unavailable")
        screen=connection.screen()
        info=connection.display.info
        formats=[p for p in info.pixmap_formats if p.depth==24]
        visuals=[v for depth in screen.allowed_depths for v in depth.visuals if v.visual_id==screen.root_visual]
        if (screen.root_depth!=24 or info.image_byte_order!=X.LSBFirst or len(formats)!=1
                or formats[0].bits_per_pixel!=32 or formats[0].scanline_pad!=32
                or len(visuals)!=1 or visuals[0].visual_class!=X.TrueColor
                or (visuals[0].red_mask,visuals[0].green_mask,visuals[0].blue_mask)!=(0xff0000,0xff00,0xff)):
            raise RuntimeError("Unsupported X11 capture pixel format")
        return connection
    except BaseException:
        connection.close()
        raise


def _process_start(pid):
    path=Path("/proc")/str(pid)
    try:
        if path.stat().st_uid!=os.getuid():
            raise ValueError("different uid")
        with (path/"stat").open("rb") as handle:
            raw=handle.read(8193)
        if len(raw)>8192:
            raise ValueError("process stat exceeds budget")
        start=int(raw.rpartition(b")")[2].split()[19])
        if not 1<=start<=2**64-1:
            raise ValueError("invalid process start")
        return start
    except (OSError,ValueError,IndexError):
        raise RuntimeError("Cannot identify authorized game window") from None


def _managed_clients(connection):
    root=connection.screen().root
    prop=root.get_property(connection.intern_atom("_NET_CLIENT_LIST"),Xatom.WINDOW,0,MAX_WINDOWS)
    if prop is None:
        return ()
    if prop.format!=32 or prop.bytes_after or len(prop.value)>MAX_WINDOWS:
        raise RuntimeError("Cannot verify X11 managed client list")
    clients=tuple(int(value) for value in prop.value)
    if any(not 1<=value<=2**32-1 for value in clients) or len(set(clients))!=len(clients):
        raise RuntimeError("Cannot verify X11 managed client list")
    return clients


def _client_frame(connection,window,managed=None):
    """Allow only a visible direct client or a single verified WM frame."""
    root=connection.screen().root
    if window.get_attributes().map_state!=X.IsViewable:
        raise RuntimeError("X11 target must be a visible client window")
    parent=window.query_tree().parent
    if xid(parent)==root.id:
        return None
    if managed is None:
        managed=_managed_clients(connection)
    if (type(parent) is int or window.id not in managed or
            xid(parent.query_tree().parent)!=root.id or
            parent.get_attributes().map_state!=X.IsViewable or
            parent.get_attributes().win_class!=X.InputOutput):
        raise RuntimeError("Cannot verify X11 managed client frame")
    return parent


def _identity(connection,window):
    _client_frame(connection,window)
    if window.get_attributes().win_class!=X.InputOutput:
        raise RuntimeError("Cannot identify authorized game window")
    prop=window.get_property(connection.intern_atom("_NET_WM_PID"),Xatom.CARDINAL,0,1)
    machine=window.get_property(Xatom.WM_CLIENT_MACHINE,Xatom.STRING,0,64)
    if (prop is None or prop.format!=32 or prop.bytes_after or len(prop.value)!=1
            or machine is None or machine.format!=8 or machine.bytes_after
            or bytes(machine.value)!=socket.gethostname().encode()):
        raise RuntimeError("Cannot identify authorized game window")
    pid=int(prop.value[0])
    if not 1<=pid<=2**32-1:
        raise RuntimeError("Cannot identify authorized game window")
    return pid,_process_start(pid)


def _target(connection,target):
    if type(target) is not int or not 1<=target<=2**32-1:
        raise ValueError("Invalid X11 target")
    return connection.create_resource_object("window",target)


def window_identity(target):
    connection=_connect()
    try:
        return _identity(connection,_target(connection,target))
    except error.XError:
        raise RuntimeError("Cannot identify authorized game window") from None
    finally:
        connection.close()


def list_windows():
    connection=_connect()
    try:
        rows=[]
        children=connection.screen().root.query_tree().children
        if len(children)>MAX_WINDOWS:
            raise RuntimeError("Cannot verify client capture obstruction")
        managed=_managed_clients(connection)
        candidates=dict((window.id,window) for window in children)
        for target in managed:
            if target not in candidates:
                candidates[target]=_target(connection,target)
        if len(candidates)>MAX_WINDOWS:
            raise RuntimeError("Cannot verify X11 managed client list")
        for window in candidates.values():
            try:
                _identity(connection,window)
                prop=window.get_property(Xatom.WM_NAME,X.AnyPropertyType,0,64)
                name=bytes(prop.value).decode("utf-8","replace") if prop and prop.format==8 else ""
                rows.append((window.id,name[:250] or f"X11 window {window.id}"))
            except (RuntimeError,error.XError):
                continue
        return rows
    finally:
        connection.close()


class X11Game:
    def __init__(self,target,allowed_keys,*,extended=(),buttons=(),stop_file=None,
                 external_stop=None,expected_identity=None,capture_only=False,capture_region=None):
        self.action_capabilities=ActionCapabilities(allowed_keys,tuple(extended),tuple(buttons))
        self.allowed_keys=allowed_keys
        if (not (allowed_keys or extended) or type(capture_only) is not bool
                or expected_identity is None):
            raise ValueError("Explicit X11 window identity and action scope are required")
        self._owner=threading.get_ident()
        self._stop_file,self._external_stop=stop_file,external_stop
        self._capture_only=capture_only
        self._capture_region=validate_region(capture_region)
        self._closed=threading.Event()
        self._stopped=threading.Event()
        self._display=None
        self._watcher=None
        self._lease=None
        self._geometry=self._observed_region=self._observed_at=self._observed_root=None
        self._capture_diagnostics=self._dispatch_diagnostics=None
        self._xerror=False
        try:
            # One cooperative cv-play lease per local X server. Abstract Unix
            # sockets avoid filesystem symlink and stale-lock-file hazards.
            self._name=local_display()
            self._lease=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
            try:
                self._lease.bind("\0cv-play-x11-v1-"+self._name)
            except OSError:
                raise RuntimeError("Another cv-play input session is active") from None
            self._display=_connect(self._name)
            self._display.set_error_handler(self._on_error)
            self.root=self._display.screen().root
            self.window=_target(self._display,target)
            self._window_identity=_identity(self._display,self.window)
            if self._window_identity!=expected_identity:
                raise RuntimeError("Authorized window identity changed")
            self.frame=_client_frame(self._display,self.window)
            self.window.change_attributes(event_mask=X.StructureNotifyMask)
            if self.frame is not None:
                self.frame.change_attributes(event_mask=X.StructureNotifyMask)
            self._sync()
            self._f12=self._keycode("f12")
            self._check()
            self._watcher=threading.Thread(target=self._watch_stop,daemon=True,name="cv-play-x11-stop")
            self._watcher.start()
        except BaseException:
            self.close()
            raise

    def _on_error(self,*_):
        self._xerror=True
        self._stopped.set()

    def _sync(self):
        self._display.sync()
        if self._xerror:
            raise RuntimeError("X11 server rejected a request")

    def _require_owner(self):
        if threading.get_ident()!=self._owner:
            raise RuntimeError("Input session must remain on its owner thread")

    def _external_cancelled(self):
        return (self._external_stop is not None and self._external_stop.is_set()) or stop_requested(self._stop_file)

    @staticmethod
    def _held(connection,keycode):
        return bool(connection.query_keymap()[keycode//8] & (1<<(keycode%8)))

    def _watch_stop(self):
        connection=None
        try:
            connection=display.Display(self._name)
            while not self._closed.wait(.02):
                if self._external_cancelled() or self._held(connection,self._f12):
                    self._stopped.set()
                    return
        except Exception:
            self._stopped.set()
        finally:
            if connection is not None:
                connection.close()

    def _keycode(self,key):
        symbol=XK.string_to_keysym(SPECIAL.get(key,key))
        code=self._display.keysym_to_keycode(symbol)
        if not code or self._display.keycode_to_keysym(code,0)!=symbol:
            raise RuntimeError("Unsupported X11 keyboard mapping")
        return code

    def _check(self):
        self._require_owner()
        if self._closed.is_set() or self._stopped.is_set() or self._external_cancelled():
            self._stopped.set()
            raise InterruptedError("Input session stopped")
        if self._held(self._display,self._f12):
            self._stopped.set()
            raise InterruptedError("F12 stop requested")
        pending=self._display.pending_events()
        if pending>1024:
            self._stopped.set()
            raise RuntimeError("Cannot identify authorized game window")
        for _ in range(pending):
            event=self._display.next_event()
            if event.type in (X.DestroyNotify,X.UnmapNotify,X.ReparentNotify):
                self._stopped.set()
                raise RuntimeError("Authorized window identity changed")
        _require_uncomposited(self._display)
        try:
            unchanged=(_identity(self._display,self.window)==self._window_identity and
                       xid(_client_frame(self._display,self.window))==xid(self.frame))
        except (RuntimeError,error.XError):
            self._stopped.set()
            raise
        if not unchanged:
            self._stopped.set()
            raise RuntimeError("Authorized window identity changed")
        focus=self._display.get_input_focus().focus
        for _ in range(32):
            if xid(focus)==self.window.id:
                break
            if type(focus) is int or xid(focus)==self.root.id:
                raise RuntimeError("Authorized game is not the visible foreground window")
            focus=focus.query_tree().parent
        else:
            raise RuntimeError("Cannot identify authorized game window")
        if self.root.query_pointer().mask & MODIFIERS:
            raise RuntimeError("Physical modifier held; stopping")

    def _bounds(self,window,*,outer=False):
        geo=window.get_geometry()
        origin=self.root.translate_coords(window,0,0)
        if not origin.same_screen:
            raise RuntimeError("Cannot determine client area")
        border=geo.border_width if outer else 0
        return (origin.x-border,origin.y-border,origin.x+geo.width+border,origin.y+geo.height+border)

    def _root_geometry(self):
        root=self.root.get_geometry()
        return (0,0,int(root.width),int(root.height))

    def _client_geometry(self):
        x,y,r,b=self._bounds(self.window)
        _,_,width,height=self._root_geometry()
        if not (0<=x<r<=width and 0<=y<b<=height
                and r-x>=2 and b-y>=2 and (r-x)*(b-y)<=MAX_PIXELS):
            raise RuntimeError("Client area is not entirely within the virtual desktop")
        return x,y,r,b

    def _rectangular(self,window):
        if self._display.has_extension("SHAPE"):
            shape=window.shape_query_extents()
            if shape.bounding_shaped or shape.clip_shaped:
                raise RuntimeError("Cannot verify client capture obstruction")

    def _check_siblings(self,parent,child,geometry):
        children=parent.query_tree().children
        if len(children)>MAX_WINDOWS:
            raise RuntimeError("Cannot verify client capture obstruction")
        ids=[window.id for window in children]
        if child.id not in ids:
            raise RuntimeError("Authorized window identity changed")
        x,y,r,b=geometry
        for sibling in children[ids.index(child.id)+1:]:
            if sibling.get_attributes().map_state==X.IsViewable:
                left,top,right,bottom=self._bounds(sibling,outer=True)
                if max(x,left)<min(r,right) and max(y,top)<min(b,bottom):
                    raise RuntimeError("Client capture area may be obstructed")

    def _point_in_client(self,px,py):
        outer=self.frame if self.frame is not None else self.window
        if xid(self.root.translate_coords(self.root,px,py).child)!=outer.id:
            return False
        return (self.frame is None or
                xid(self.frame.translate_coords(self.root,px,py).child)==self.window.id)

    def _check_capture_area(self,geometry):
        self._rectangular(self.window)
        outer=self.frame if self.frame is not None else self.window
        if self.frame is not None:
            self._rectangular(self.frame)
            x,y,r,b=geometry
            left,top,right,bottom=self._bounds(self.frame)
            if not (left<=x<r<=right and top<=y<b<=bottom):
                raise RuntimeError("Cannot verify client capture obstruction")
            self._check_siblings(self.frame,self.window,geometry)
        self._check_siblings(self.root,outer,geometry)
        for fx in (.05,.5,.95):
            for fy in (.05,.5,.95):
                if not self._point_in_client(*region_point(geometry,(fx,fy))):
                    raise RuntimeError("Client capture area may be obstructed")

    def capture_diagnostics(self):
        return self._capture_diagnostics

    def dispatch_diagnostics(self):
        return dict(self._dispatch_diagnostics) if self._dispatch_diagnostics is not None else None

    def observe(self):
        self._geometry=self._observed_region=self._observed_at=self._observed_root=None
        self._capture_diagnostics=dict(backend="x11-getimage-root-region",geometry=None,
                                       occlusion_check="stacking rectangles and nine client samples",quality=None,
                                       frame_xid=str(self.frame.id) if self.frame is not None else None)
        self._check()
        root_geometry=self._root_geometry()
        geometry=self._client_geometry()
        self._capture_diagnostics["geometry"]=geometry
        self._capture_diagnostics["root_geometry"]=root_geometry
        self._check_capture_area(geometry)
        cropped=region_geometry(geometry,self._capture_region)
        if self._capture_region is not None:
            self._capture_diagnostics.update(capture_region=self._capture_region,capture_geometry=cropped)
        x,y,r,b=cropped
        captured_at=time.monotonic()
        result=self.root.get_image(x,y,r-x,b-y,X.ZPixmap,0xffffffff)
        if result is None or len(result.data)!=(r-x)*(b-y)*4:
            raise RuntimeError("Unsupported X11 capture pixel format")
        image=Image.frombytes("RGB",(r-x,b-y),result.data,"raw","BGRX")
        self._check()
        if self._root_geometry()!=root_geometry:
            raise RuntimeError("X11 root geometry changed during capture")
        if self._client_geometry()!=geometry:
            raise RuntimeError("Client geometry changed during capture")
        self._check_capture_area(geometry)
        quality=capture_quality(image)
        self._capture_diagnostics["quality"]=quality
        if quality["suspect"] and not self._capture_only:
            raise RuntimeError("Native capture is suspect blank; use capture-only preview and verify the target")
        obs=replace(Observation.from_image(image),geometry=geometry,captured_at=captured_at)
        self._geometry,self._observed_region,self._observed_at,self._observed_root=geometry,cropped,captured_at,root_geometry
        return obs

    def _guard(self):
        self._check()
        if self._observed_root is not None and self._root_geometry()!=self._observed_root:
            raise RuntimeError("X11 root geometry changed since observation")
        if self._geometry is None or self._client_geometry()!=self._geometry:
            raise RuntimeError("Client geometry changed since observation")
        self._check_capture_area(self._geometry)

    def _fresh(self):
        self._guard()
        if self._observed_at is None or not 0<=time.monotonic()-self._observed_at<=1:
            raise RuntimeError("Native observation is stale before dispatch")

    def _send(self,event,detail=0,**kwargs):
        row=self._dispatch_diagnostics
        row["attempted_events"]+=1
        try:
            # Even after a latched asynchronous error, attempt explicit release.
            # The X11 protocol acknowledges request processing, not game delivery.
            self._xerror=False
            xtest.fake_input(self._display,event,detail,**kwargs)
            self._sync()
        except BaseException:
            row["rejected_events"]+=1
            self._stopped.set()
            raise
        row["accepted_events"]+=1

    def _wait(self,seconds,guard=None):
        end=time.monotonic()+seconds
        while True:
            self._guard()
            if guard is not None:
                guard()
            remaining=end-time.monotonic()
            if remaining<=0:
                return
            self._stopped.wait(min(.02,remaining))

    def _keyboard(self,keys,duration):
        codes=[self._keycode(key) for key in keys]
        if len(set(codes))!=len(codes) or any(self._held(self._display,code) for code in codes):
            raise RuntimeError("Key already held; stopping")
        pressed=[]
        self._fresh()
        try:
            for code in codes:
                self._guard()
                if self._held(self._display,code):
                    raise RuntimeError("Key already held; stopping")
                pressed.append(code)
                self._send(X.KeyPress,code)
            self._wait(duration)
        finally:
            failure=None
            for code in reversed(pressed):
                try:
                    self._send(X.KeyRelease,code)
                except BaseException as exc:
                    failure=failure or exc
            if failure is not None:
                raise failure

    def _pointer_target(self,point):
        self._guard()
        target=region_point(self._observed_region,point)
        if not self._point_in_client(*target):
            raise RuntimeError("Pointer target is not in the authorized game")
        return target

    def _cursor(self):
        position=self.root.query_pointer()
        if not position.same_screen:
            raise RuntimeError("Cannot verify cursor position")
        return position.root_x,position.root_y

    def _move(self,point):
        target=self._pointer_target(point)
        self._send(X.MotionNotify,root=self.root.id,x=target[0],y=target[1])
        if self._cursor()!=target or self._pointer_target(point)!=target:
            raise RuntimeError("Pointer target changed")
        self._dispatch_diagnostics["cursor_verified_moves"]+=1
        return target

    def _mouse(self,action):
        if self.root.query_pointer().mask & BUTTON_MASK:
            raise RuntimeError("Mouse button already held; stopping")
        points=[]
        if action.kind=="drag":
            count=max(1,(action.duration_ms+19)//20)
            points=[tuple(a+(b-a)*i/count for a,b in zip(action.point,action.end)) for i in range(1,count+1)]
            for point in (action.point,*points):
                self._pointer_target(point)
        self._fresh()
        last=self._move(action.point)
        current=action.point
        def guard():
            if self._cursor()!=last or self._pointer_target(current)!=last:
                raise RuntimeError("Cursor or pointer target changed during mouse action")
        if action.kind=="move":
            return
        if self.root.query_pointer().mask & BUTTON_MASK:
            raise RuntimeError("Mouse button already held; stopping")
        self._fresh()
        if action.kind=="scroll":
            button=4 if action.ticks>0 else 5
            for _ in range(abs(action.ticks)):
                guard()
                try:
                    self._send(X.ButtonPress,button)
                finally:
                    self._send(X.ButtonRelease,button)
            return
        button={"left":1,"middle":2,"right":3}[action.button]
        guard()
        try:
            self._send(X.ButtonPress,button)
            if action.kind=="click":
                self._wait(.025,guard)
            else:
                for point in points:
                    self._wait(action.duration_ms/1000/len(points),guard)
                    last=self._move(point)
                    current=point
            guard()
        finally:
            self._send(X.ButtonRelease,button)

    def act(self,action):
        self._require_owner()
        self._dispatch_diagnostics=dict(backend="x11-xtest",attempted_events=0,accepted_events=0,
                                        rejected_events=0,cursor_verified_moves=0,completed=False,
                                        game_delivery_verified=False)
        if self._capture_only:
            raise RuntimeError("Capture-only session cannot dispatch input")
        self.action_capabilities.authorize(action)
        self._fresh()
        if isinstance(action,Action):
            self._keyboard((action.key,),.025)
        elif action.kind in ("hold","chord"):
            self._keyboard(action.keys,action.duration_ms/1000)
        else:
            self._mouse(action)
        self._dispatch_diagnostics["completed"]=True
        return Outcome()

    def reset(self,seed):
        raise NotImplementedError("Automatic X11 game reset is not supported")

    def close(self):
        self._require_owner()
        self._closed.set()
        try:
            if self._watcher is not None and self._watcher.is_alive():
                self._watcher.join(timeout=1)
                if self._watcher.is_alive():
                    raise RuntimeError("X11 stop watcher did not exit")
        finally:
            try:
                if self._display is not None:
                    self._display.close()
                    self._display=None
            finally:
                if self._lease is not None:
                    self._lease.close()
                    self._lease=None
