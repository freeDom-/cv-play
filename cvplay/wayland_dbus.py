"""Internal experimental transport; no desktop connection factory or CLI.

Caller supplies a dedicated connected dbus-next bus. Only ScreenCast metadata
methods and predicted Request/Session Close are supported. No FD negotiation,
capture or input. This transport is not registered as a native backend.
"""
import asyncio
import re

from .wayland_session import PREFIX

DEST="org.freedesktop.portal.Desktop"
SC=DEST.rsplit(".",1)[0]+".ScreenCast"
REQUEST="org.freedesktop.portal.Request"
SESSION="org.freedesktop.portal.Session"
DAEMON="org.freedesktop.DBus"
DAEMON_PATH="/org/freedesktop/DBus"
UNIQUE=re.compile(r":[0-9]{1,10}\.[0-9]{1,10}")


class PortalTransport:
    def __init__(self,bus):
        from dbus_next import Message,MessageType,Variant
        self.Message,self.Type,self.Variant=Message,MessageType,Variant
        self.bus=bus
        self.sender=bus.unique_name
        if not isinstance(self.sender,str) or not UNIQUE.fullmatch(self.sender):
            raise ValueError("Dedicated connected bus required")
        self.revoked=asyncio.Event()
        self.owner=None
        self.session=None
        self.pending=None
        self.response=None
        self.requests=set()
        self.stage=0
        self.closed=False
        self.bus.add_message_handler(self._signal)
        self.watcher=asyncio.create_task(self._watch())

    async def _watch(self):
        try:
            await self.bus.wait_for_disconnect()
        except Exception:
            pass
        finally:
            self.revoked.set()

    async def _call(self,destination,path,interface,member,signature="",body=None,
                    *,allow_missing=False):
        reply=await self.bus.call(self.Message(destination=destination,path=path,
            interface=interface,member=member,signature=signature,body=body or []))
        if reply is None or reply.sender!=destination:
            raise RuntimeError("Unverified D-Bus reply")
        if reply.message_type==self.Type.ERROR:
            if allow_missing and reply.error_name=="org.freedesktop.DBus.Error.UnknownObject":
                return None
            raise RuntimeError("D-Bus call refused")
        if reply.message_type!=self.Type.METHOD_RETURN:
            raise RuntimeError("Invalid D-Bus reply")
        return reply

    async def _match(self,rule):
        reply=await self._call(DAEMON,DAEMON_PATH,DAEMON,"AddMatch","s",[rule])
        if reply.signature!="":
            raise RuntimeError("Invalid D-Bus match reply")

    async def _get_owner(self):
        reply=await self._call(DAEMON,DAEMON_PATH,DAEMON,"GetNameOwner","s",[DEST])
        if reply.signature!="s" or len(reply.body)!=1 or not UNIQUE.fullmatch(reply.body[0]):
            raise RuntimeError("Invalid portal owner")
        return reply.body[0]

    def _own_path(self,path,kind):
        owner=self.sender[1:].replace(".","_")
        return isinstance(path,str) and re.fullmatch(
            re.escape(f"{PREFIX}/{kind}/{owner}/")+"cvplay_[0-9a-f]{32}",path) is not None

    def _signal(self,msg):
        if msg.message_type!=self.Type.SIGNAL:
            return
        if (msg.sender==DAEMON and msg.path==DAEMON_PATH and msg.interface==DAEMON
                and msg.member=="NameOwnerChanged" and msg.signature=="sss"
                and len(msg.body)==3 and msg.body[0]==DEST):
            # Also latch changes during the initial GetNameOwner handshake.
            self.revoked.set()
        if not self.owner or msg.sender!=self.owner:
            return
        if msg.path==self.session and msg.interface==SESSION and msg.member=="Closed":
            self.revoked.set()
        if (self.pending is not None and msg.path==self.pending and
                msg.interface==REQUEST and msg.member=="Response" and
                self.response is not None and not self.response.done()):
            if msg.signature!="ua{sv}" or len(msg.body)!=2:
                self.response.set_exception(RuntimeError("Invalid response signature"))
            else:
                self.response.set_result((msg.path,msg.body[0],msg.body[1]))

    async def _pin_owner(self):
        if self.owner is None:
            await self._match("type='signal',sender='org.freedesktop.DBus',"
                              "interface='org.freedesktop.DBus',member='NameOwnerChanged',"
                              "arg0='org.freedesktop.portal.Desktop'")
            self.owner=await self._get_owner()
        if await self._get_owner()!=self.owner or self.revoked.is_set():
            raise RuntimeError("Portal owner changed")

    async def capability_version(self):
        """Read prerequisites on the same pinned connection as the handshake."""
        if self.stage or self.session is not None or self.closed:
            raise RuntimeError("Invalid capability check")
        await self._pin_owner()
        values=[]
        for name in ("version","AvailableSourceTypes"):
            reply=await self._call(self.owner,PREFIX,"org.freedesktop.DBus.Properties",
                                   "Get","ss",[SC,name])
            if (reply.signature!="v" or len(reply.body)!=1 or
                    reply.body[0].signature!="u"):
                raise RuntimeError("Invalid capability property")
            values.append(reply.body[0].value)
        await self._pin_owner()
        return values[0] if values[1]&2 else None

    async def arm_session(self,path):
        if self.session is not None or not self._own_path(path,"session"):
            raise RuntimeError("Invalid session path")
        self.session=path
        await self._pin_owner()
        await self._match(f"type='signal',sender='{self.owner}',interface='{SESSION}',"
                          f"member='Closed',path='{path}'")
        await self._pin_owner()

    def _decode(self,value,depth=0):
        if depth>8:
            raise RuntimeError("Response nesting limit")
        if isinstance(value,self.Variant):
            return self._decode(value.value,depth+1)
        if type(value) is dict:
            if len(value)>64:
                raise RuntimeError("Response size limit")
            return {k:self._decode(v,depth+1) for k,v in value.items()}
        if type(value) in (tuple,list):
            if len(value)>64:
                raise RuntimeError("Response size limit")
            return [self._decode(v,depth+1) for v in value]
        if type(value) is str and len(value)<=4096 or type(value) in (int,bool):
            return value
        raise RuntimeError("Unsupported response value")

    def _results(self,results):
        # Preserve the protocol types of fields used as authority evidence;
        # do not accept a signed integer or string in place of a uint32.
        for name,signature in (("session_handle","s"),("streams","a(ua{sv})")):
            if name in results and results[name].signature!=signature:
                raise RuntimeError("Invalid portal result signature")
        if "streams" in results:
            for _,props in results["streams"].value:
                for name,signature in (("source_type","u"),("size","(ii)"),("pipewire-serial","t")):
                    if name in props and props[name].signature!=signature:
                        raise RuntimeError("Invalid stream property signature")
        return self._decode(results)

    async def request(self,method,args,expected):
        shapes={"CreateSession":"a{sv}","SelectSources":"oa{sv}","Start":"osa{sv}"}
        if (self.stage>=3 or method!=tuple(shapes)[self.stage] or
                type(args) is not tuple or not args or self.pending is not None or self.revoked.is_set()
                or not self._own_path(expected,"request") or expected in self.requests
                or len(self.requests)>=3 or not self.owner):
            raise RuntimeError("Invalid request")
        # Only the contract's fixed options and signatures are supported.
        options=args[-1]
        keys={"CreateSession":{"session_handle_token","handle_token"},
              "SelectSources":{"types","multiple","persist_mode","handle_token"},
              "Start":{"handle_token"}}[method]
        if type(options) is not dict or set(options)-keys or options.get("handle_token")!=expected.rsplit("/",1)[1]:
            raise RuntimeError("Invalid options")
        if method=="CreateSession":
            if len(args)!=1 or options.get("session_handle_token")!=self.session.rsplit("/",1)[1]:
                raise RuntimeError("Invalid session request")
        elif args[0]!=self.session or (method=="Start" and args[:-1]!=(self.session,"")):
            raise RuntimeError("Invalid session request")
        if method=="SelectSources" and (len(args)!=2 or options.get("types")!=2
                or options.get("multiple") is not False or options.get("persist_mode",0)!=0):
            raise RuntimeError("Invalid capture scope")
        sigs={"handle_token":"s","session_handle_token":"s","types":"u","multiple":"b","persist_mode":"u"}
        body=list(args[:-1])+[{key:self.Variant(sigs[key],value) for key,value in options.items()}]
        self.pending=expected
        self.requests.add(expected)
        self.stage+=1
        self.response=asyncio.get_running_loop().create_future()
        try:
            await self._match(f"type='signal',sender='{self.owner}',interface='{REQUEST}',"
                              f"member='Response',path='{expected}'")
            if self.revoked.is_set():
                raise RuntimeError("Portal revoked")
            reply=await self._call(self.owner,PREFIX,SC,method,shapes[method],body)
            if reply.signature!="o" or len(reply.body)!=1:
                raise RuntimeError("Invalid request reply")
            if reply.body[0]!=expected:
                return reply.body[0],expected,2,{}
            path,code,results=await self.response
            return reply.body[0],path,code,self._results(results)
        finally:
            if not self.response.done():
                self.response.cancel()
            elif not self.response.cancelled():
                self.response.exception()
            self.response=None
            self.pending=None

    async def close_request(self,path):
        if path not in self.requests:
            # The contract can predict a request before the transport starts.
            if self._own_path(path,"request"):
                return
            raise RuntimeError("Invalid close request")
        reply=await self._call(self.owner,path,REQUEST,"Close",allow_missing=True)
        if reply is not None and reply.signature!="":
            raise RuntimeError("Invalid request close reply")

    async def close_session(self,path):
        if path!=self.session:
            raise RuntimeError("Invalid close session")
        reply=await self._call(self.owner,path,SESSION,"Close",allow_missing=True)
        if reply is not None and reply.signature!="":
            raise RuntimeError("Invalid session close reply")

    async def disconnect(self):
        if self.closed:
            return
        self.closed=True
        self.bus.remove_message_handler(self._signal)
        self.bus.disconnect()
        # Shield the watcher: dbus-next's disconnect future is shared.
        await asyncio.shield(self.watcher)
