"""Private-bus experiment only; no PipeWire client or desktop entry point.

A dedicated dbus-next connection with Unix FD negotiation is required.
Consume and close received descriptors synchronously in the message handler,
including late replies to cancelled requests. Never expose the descriptor.
"""
import asyncio
import os
import socket
import stat

from .wayland_dbus import PortalTransport,SC,PREFIX


def close_received(fds):
    ok=True
    for fd in set(fds):
        try:
            os.close(fd)
        except OSError:
            ok=False
    return ok


def validate_socket(fd):
    if type(fd) is not int or fd<0 or not stat.S_ISSOCK(os.fstat(fd).st_mode):
        raise RuntimeError("Invalid remote descriptor")
    os.set_inheritable(fd,False)
    sock=socket.socket(fileno=fd)
    try:
        if sock.family!=socket.AF_UNIX or sock.getsockopt(socket.SOL_SOCKET,socket.SO_TYPE)!=socket.SOCK_STREAM:
            raise RuntimeError("Unsupported remote socket")
        sock.getpeername()  # Must be connected; never read or write stream bytes.
    finally:
        sock.detach()


class RemoteProbeTransport(PortalTransport):
    def __init__(self,bus):
        self.remote_serial=None
        self.remote_reply=None
        self.remote_attempted=False
        self.fd_cleanup_failed=False
        super().__init__(bus)

    def _accept_remote(self,fd):
        # Default probe consumes the original descriptor without retaining it.
        validate_socket(fd)

    def _signal(self,msg):
        # Manually own the one FD-bearing reply rather than leaving descriptors
        # on a cancelled bus.call future. Unexpected FDs are consumed too.
        fds=msg.unix_fds
        matched=(self.remote_serial is not None and
                 msg.reply_serial==self.remote_serial and
                 msg.message_type in (self.Type.METHOD_RETURN,self.Type.ERROR))
        if not matched and not fds:
            return super()._signal(msg)
        valid=False
        try:
            if (matched and msg.sender==self.owner and
                    msg.message_type==self.Type.METHOD_RETURN and
                    msg.signature=="h" and msg.body==[0] and len(fds)==1 and
                    not self.revoked.is_set() and self.remote_reply is not None and
                    not self.remote_reply.done()):
                self._accept_remote(fds[0])
                valid=True
        except (OSError,ValueError,RuntimeError):
            valid=False
        finally:
            if not close_received(fds):
                self.fd_cleanup_failed=True
                valid=False
            msg.unix_fds=[]
        if matched:
            if self.remote_reply is not None and not self.remote_reply.done():
                self.remote_reply.set_result(valid)
        else:
            self.revoked.set()
        return True

    async def probe_remote(self,session):
        if (self.stage!=3 or self.pending is not None or self.remote_attempted or
                session!=self.session or self.revoked.is_set() or self.closed):
            raise RuntimeError("Invalid remote probe")
        self.remote_attempted=True
        await self._pin_owner()
        self.remote_serial=self.bus.next_serial()
        self.remote_reply=asyncio.get_running_loop().create_future()
        try:
            await self.bus.send(self.Message(destination=self.owner,path=PREFIX,
                interface=SC,member="OpenPipeWireRemote",signature="oa{sv}",
                body=[session,{}],serial=self.remote_serial))
            if not await self.remote_reply:
                raise RuntimeError("Remote descriptor refused")
            return True
        finally:
            if not self.remote_reply.done():
                self.remote_reply.cancel()
            # Retain serial to consume a late reply during session cleanup.

    async def disconnect(self):
        # Keep the FD handler installed until the connection has disconnected.
        if not self.closed:
            self.closed=True
            self.bus.disconnect()
        await asyncio.shield(self.watcher)
        if self.fd_cleanup_failed:
            raise RuntimeError("Remote descriptor cleanup failed")
