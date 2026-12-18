"""Disposable game-like windows on the explicitly isolated Xvfb display.

The fixture owns its X connection on a dedicated thread. The production
backend sees only pixels and normal OS events. Test assertions use a separate
fixture-side event log, never a hidden-state adapter or simulated dispatch.
"""
from contextlib import contextmanager
import os
import queue
import socket
import threading
import time

MENU_COLORS=(0x203040,0x405020,0x502040,0x204050)
MENU_POINTS=((60,60),(200,100),(115,180))


class Fixture:
    def __init__(self,kind,*,managed=False):
        if os.environ.get("CVPLAY_X11_TEST")!="1":
            raise RuntimeError("Use only an isolated Xvfb test display")
        if type(managed) is not bool or (managed and os.environ.get("CVPLAY_OPENBOX_TEST")!="1"):
            raise RuntimeError("Managed fixtures require isolated Openbox qualification")
        self.kind=kind
        self.managed=managed
        self.window=None
        self.frame=None
        self.stage=0
        self.position=80
        self.received=[]
        self.input_events=0
        self.ready=threading.Event()
        self.stop=threading.Event()
        self.commands=queue.Queue()
        self.lock=threading.Lock()
        self.error=None
        self.thread=threading.Thread(target=self._run,daemon=True)
        self.thread.start()
        if not self.ready.wait(15 if managed else 5) or self.error:
            self.close()
            raise RuntimeError("Native fixture setup failed") from self.error

    def snapshot(self):
        with self.lock:
            return dict(stage=self.stage,position=self.position,received=list(self.received))

    def input_event_count(self):
        with self.lock:
            return self.input_events

    def command(self,name):
        done=threading.Event()
        self.commands.put((name,done))
        if not done.wait(3) or self.error:
            raise RuntimeError("Fixture command failed") from self.error

    def close(self):
        self.stop.set()
        self.thread.join(5)
        if self.thread.is_alive():
            raise RuntimeError("Native fixture did not stop")

    def _run(self):
        from Xlib import X,Xatom,XK,Xutil,display
        conn=None
        try:
            conn=display.Display()
            root=conn.screen().root
            window=root.create_window(40,50,320,240,0,conn.screen().root_depth,
                X.InputOutput,X.CopyFromParent,background_pixel=MENU_COLORS[0],
                event_mask=X.KeyPressMask|X.KeyReleaseMask|X.ButtonPressMask|
                           X.ButtonReleaseMask|X.ExposureMask)
            window.set_wm_name("cv-play disposable "+self.kind+" fixture")
            window.set_wm_client_machine(socket.gethostname())
            window.change_property(conn.intern_atom("_NET_WM_PID"),Xatom.CARDINAL,32,[os.getpid()])
            if self.managed:
                # Match the managed-client qualification: publish hints before
                # mapping, then wait for the real WM to reparent the client.
                clients=conn.intern_atom("_NET_CLIENT_LIST")
                wm_owner=conn.get_selection_owner(conn.intern_atom("WM_S0"))
                if not getattr(wm_owner,"id",wm_owner):
                    raise RuntimeError("No Openbox window manager owns the isolated display")
                window.set_wm_class("cvplay-test","CVPlayTest")
                window.change_property(conn.intern_atom("_NET_WM_WINDOW_TYPE"),Xatom.ATOM,32,
                                       [conn.intern_atom("_NET_WM_WINDOW_TYPE_NORMAL")])
                window.set_wm_hints(flags=Xutil.InputHint,input=1)
                window.set_wm_normal_hints(flags=Xutil.PMinSize|Xutil.PMaxSize,
                    min_width=320,min_height=240,max_width=320,max_height=240)
                conn.sync()
            window.map()
            if self.managed:
                conn.sync()
                deadline=time.monotonic()+10
                while not self.stop.is_set() and time.monotonic()<deadline:
                    prop=root.get_property(clients,Xatom.WINDOW,0,256)
                    parent=window.query_tree().parent
                    if (prop is not None and prop.format==32 and not prop.bytes_after and
                            window.id in prop.value and window.get_attributes().map_state==X.IsViewable and
                            parent.id!=root.id and parent.query_tree().parent.id==root.id):
                        self.frame=parent.id
                        break
                    self.stop.wait(.025)
                if self.frame is None:
                    raise RuntimeError("Managed gameplay fixture was not reparented")
            window.set_input_focus(X.RevertToParent,X.CurrentTime)
            if self.managed:
                conn.sync()
                deadline=time.monotonic()+3
                while not self.stop.is_set() and time.monotonic()<deadline:
                    focus=conn.get_input_focus().focus
                    if getattr(focus,"id",focus)==window.id:
                        break
                    self.stop.wait(.025)
                else:
                    raise RuntimeError("Managed gameplay fixture did not receive focus")
            gc=window.create_gc(foreground=0xffffff)
            conn.sync()
            self.window=window.id

            def paint():
                gc.change(foreground=MENU_COLORS[self.stage] if self.kind=="menu" else 0x203040)
                window.fill_rectangle(gc,0,0,320,240)
                gc.change(foreground=0xabcdef)
                if self.kind=="menu":
                    if self.stage<len(MENU_POINTS):
                        x,y=MENU_POINTS[self.stage]
                        window.fill_rectangle(gc,x-24,y-17,49,35)
                    else:
                        window.fill_rectangle(gc,30,30,260,180)
                else:
                    # A static, visually varied playfield is not a blank capture.
                    # Keep the moving object small to exercise localized recognition.
                    gc.change(foreground=0x456789)
                    window.fill_rectangle(gc,16,16,288,16)
                    window.fill_rectangle(gc,16,208,288,16)
                    gc.change(foreground=0xabcdef)
                    window.fill_rectangle(gc,self.position,100,24,24)
                conn.sync()

            paint()
            self.ready.set()
            w_code=conn.keysym_to_keycode(XK.string_to_keysym("w"))
            while not self.stop.is_set():
                try:
                    name,done=self.commands.get_nowait()
                except queue.Empty:
                    pass
                else:
                    with self.lock:
                        if name=="reset":
                            self.stage,self.position=0,80
                            self.received.clear()
                        elif name=="advance":
                            self.stage=min(3,self.stage+1)
                        elif self.kind=="movement" and name in ("motion-away","motion-return"):
                            # Synchronized fixture paint, not input. Do not reset the delivery log.
                            self.position=160 if name=="motion-away" else 80
                        else:
                            raise ValueError("Invalid fixture command")
                        paint()
                    done.set()
                pending=conn.pending_events()
                for _ in range(pending):
                    event=conn.next_event()
                    with self.lock:
                        if event.type in (X.KeyPress,X.KeyRelease,X.ButtonPress,X.ButtonRelease):
                            self.input_events+=1
                        if event.type==X.Expose:
                            paint()
                        elif event.type==X.ButtonRelease:
                            self.received.append(("button",event.detail,event.event_x,event.event_y))
                            if self.kind=="menu" and event.detail==1 and self.stage<len(MENU_POINTS):
                                x,y=MENU_POINTS[self.stage]
                                if abs(event.event_x-x)<=24 and abs(event.event_y-y)<=17:
                                    self.stage+=1
                                    paint()
                        elif event.type==X.KeyPress:
                            self.received.append(("key",event.detail))
                            if self.kind=="movement" and event.detail==w_code:
                                self.position=20+(self.position-20+35)%245
                                paint()
                self.stop.wait(.005)
        except BaseException as exc:
            self.error=exc
            self.ready.set()
        finally:
            if conn is not None:
                conn.close()


@contextmanager
def fixture(kind,*,managed=False):
    game=Fixture(kind,managed=managed)
    try:
        yield game
    finally:
        game.close()
        if game.error:
            raise RuntimeError("Native fixture failed") from game.error
