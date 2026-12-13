"""Independent cooperative stop watchdog with a private per-session sentinel.

The monitor has no input authority. It can latch stop after lost heartbeats or
parent exit; it cannot release a key held by an abruptly killed process.
"""
import errno
import multiprocessing as mp
import sys
from pathlib import Path
import shutil
import tempfile
import threading
import time

from .integration import stop_requested

_WINDOWS=sys.platform=="win32"


def _latch(path):
    try:
        with path.open("x", encoding="ascii") as fp:
            fp.write("stop\n")
    except FileExistsError:
        pass


def _retry_io(operation,deadline):
    """Retry only Windows sharing/access violations, without extending deadline."""
    while True:
        try:
            return operation()
        except PermissionError as exc:
            if (getattr(exc,"winerror",None) not in (5,32,33) and
                    not (_WINDOWS and exc.errno==errno.EACCES)):
                raise
            remaining=deadline-time.monotonic()
            if remaining<=0:
                raise
            time.sleep(min(.005,remaining))


def _monitor(root, timeout):
    root = Path(root)
    sentinel = root/"stop"
    heartbeat = root/"heartbeat"
    try:
        parent = mp.parent_process()
        if parent is None:
            raise RuntimeError("Monitor requires a parent")
        last = heartbeat.read_text(encoding="ascii")
        (root/"ready").touch(exist_ok=False)
        deadline = time.monotonic()+timeout
        while not stop_requested(sentinel):
            if not parent.is_alive():
                break
            current = _retry_io(lambda:heartbeat.read_text(encoding="ascii"),deadline)
            now = time.monotonic()
            if now >= deadline:
                break
            if current != last:
                last = current
                deadline = now+timeout
            time.sleep(min(.02, max(0,deadline-now)))
    finally:
        _latch(sentinel)


class Watchdog:
    """Spawn a process and require heartbeats from the owner, not a timer thread.

    Only use with a cooperative adapter that checks stop_file during every
    action. A missing monitor, stop file or inaccessible directory fails closed.
    """
    def __init__(self, *, timeout_ms=1500):
        if type(timeout_ms) is not int or not 250 <= timeout_ms <= 10000:
            raise ValueError("Invalid watchdog timeout")
        self.timeout_ms = timeout_ms
        self.root = None
        self.process = None
        self.counter = 0
        self._owner = None
        self._closed = False

    @property
    def stop_file(self):
        if self.root is None:
            raise RuntimeError("Watchdog has not started")
        return self.root/"stop"

    def start(self):
        if self.root is not None:
            raise RuntimeError("Watchdog is single use")
        self._owner = threading.get_ident()
        self.root = Path(tempfile.mkdtemp(prefix="cv-play-watchdog-")).resolve()
        try:
            (self.root/"heartbeat").write_text("0",encoding="ascii")
            self.process = mp.get_context("spawn").Process(
                target=_monitor,args=(str(self.root),self.timeout_ms/1000),
                name="cv-play-watchdog",daemon=True)
            self.process.start()
            deadline = time.monotonic()+5
            while not (self.root/"ready").is_file():
                if not self.process.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("Watchdog did not start")
                time.sleep(.01)
            self.pulse()
            return self
        except BaseException:
            self.close()
            raise

    def stopped(self):
        if self._closed or self.root is None or self.process is None:
            return True
        if stop_requested(self.stop_file):
            return True
        if not self.process.is_alive():
            _latch(self.stop_file)
            return True
        return False

    def pulse(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError("Heartbeat must come from the session owner")
        if self.stopped():
            raise InterruptedError("Watchdog stopped")
        self.counter += 1
        pending = self.root/"heartbeat.new"
        try:
            pending.write_text(str(self.counter),encoding="ascii")
            # Atomic replacement prevents torn heartbeat reads.
            _retry_io(lambda:pending.replace(self.root/"heartbeat"),
                      time.monotonic()+min(.1,self.timeout_ms/4000))
        except OSError:
            _latch(self.stop_file)
            raise
        if self.stopped():
            raise InterruptedError("Watchdog stopped")

    def request_stop(self):
        _latch(self.stop_file)

    def close(self):
        if self._closed or self.root is None:
            return
        if threading.get_ident() != self._owner:
            raise RuntimeError("Watchdog must close on its owner thread")
        self.request_stop()
        if self.process is not None and self.process.pid is not None:
            self.process.join(2)
            if self.process.is_alive():
                # Keep the sentinel; never claim orderly shutdown.
                raise TimeoutError("Watchdog did not exit")
        shutil.rmtree(self.root,ignore_errors=False)
        self._closed = True

    def __enter__(self):
        return self.start()

    def __exit__(self,*args):
        self.close()


def watchdog_demo(*, timeout_ms=500):
    """Fault injection with no desktop capture, input or external endpoint."""
    with Watchdog(timeout_ms=timeout_ms) as monitor:
        # start() has already sent the initial owner heartbeat. Withhold
        # further pulses deliberately, rather than racing the monitor expiry.
        start = time.monotonic()
        deadline = start+timeout_ms/1000+3
        while not monitor.stopped() and time.monotonic()<deadline:
            time.sleep(.02)
        stopped = monitor.stopped()
        if not stopped or not monitor.stop_file.exists():
            raise RuntimeError("Watchdog did not latch stop")
        return dict(stop_latched=True, elapsed_ms=(time.monotonic()-start)*1000,
                    timeout_ms=timeout_ms, input_dispatched=False,
                    input_cleanup_verified=False)
