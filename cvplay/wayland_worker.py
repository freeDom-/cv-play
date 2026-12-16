"""Experimental fixture-only portal FD handoff; no CLI or registered backend.

The trusted test harness supplies a compiled helper and its isolated environment.
Never accept a helper path or environment from a portal response.
"""
import asyncio
import os
from pathlib import Path
import re
import subprocess

from .wayland_remote import RemoteProbeTransport,close_received
from .wayland_session import uint

FRAME=re.compile(rb"frame 320 240 ([0-9a-f]{16})\n")


class FrameProbeTransport(RemoteProbeTransport):
    def __init__(self,bus,helper,environment):
        self.helper=Path(helper).resolve(strict=True)
        if not self.helper.is_file():
            raise ValueError("Invalid fixture helper")
        self.environment=dict(environment)
        self.remote_fd=None
        self.want_frame=False
        self.worker=None
        self.worker_cleanup_failed=False
        super().__init__(bus)

    def _accept_remote(self,fd):
        super()._accept_remote(fd)
        if self.want_frame:
            if self.remote_fd is not None:
                raise RuntimeError("Duplicate descriptor")
            # os.dup returns a non-inheritable descriptor. Only pass_fds
            # grants inheritance to the one child.
            self.remote_fd=os.dup(fd)

    def _close_remote(self):
        if self.remote_fd is not None:
            fd,self.remote_fd=self.remote_fd,None
            if not close_received([fd]):
                self.fd_cleanup_failed=True

    def _reap_worker(self):
        if self.worker is None:
            return
        try:
            if self.worker.poll() is None:
                self.worker.kill()
            self.worker.wait(timeout=1.)
        except (OSError,subprocess.TimeoutExpired):
            self.worker_cleanup_failed=True
        finally:
            if self.worker.stdout is not None:
                self.worker.stdout.close()

    async def probe_frame(self,session,node,serial):
        if (not uint(node,2**32-2) or not node or not uint(serial,2**64-1)
                or not serial or self.worker is not None or self.want_frame):
            raise RuntimeError("Invalid frame identity")
        self.want_frame=True
        try:
            await super().probe_remote(session)
            if self.remote_fd is None or self.revoked.is_set() or self.fd_cleanup_failed:
                raise RuntimeError("Remote descriptor unavailable")
            fd=self.remote_fd
            self.worker=subprocess.Popen(
                [str(self.helper),str(fd),str(node),str(serial),"--frame"],
                env=self.environment,pass_fds=(fd,),stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,stdin=subprocess.DEVNULL)
            # Parent does not retain a usable connection while worker runs.
            self._close_remote()
            if self.fd_cleanup_failed:
                raise RuntimeError("Remote descriptor cleanup failed")
            while self.worker.poll() is None:
                await asyncio.sleep(.01)
            # Native helper is trusted and writes only a single short line.
            # Excessive output blocks the pipe and is bounded by the outer
            # handshake deadline. Never log child output or stderr.
            raw=self.worker.stdout.read(129)
            match=FRAME.fullmatch(raw)
            if self.worker.returncode!=0 or match is None or self.revoked.is_set():
                raise RuntimeError("Frame worker refused")
            return dict(width=320,height=240,checksum=match[1].decode("ascii"))
        finally:
            self.want_frame=False
            self._close_remote()
            self._reap_worker()

    async def disconnect(self):
        self._close_remote()
        self._reap_worker()
        await super().disconnect()
        if self.worker_cleanup_failed:
            raise RuntimeError("Frame worker cleanup failed")
