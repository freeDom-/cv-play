import os
import socket
import sys

import pytest

from cvplay.wayland_remote import close_received,validate_socket


pytestmark=pytest.mark.skipif(sys.platform!="linux",reason="Unix descriptor probe")


def test_connected_socket_validation_does_not_consume_or_close():
    a,b=socket.socketpair()
    try:
        os.set_inheritable(a.fileno(),True)
        validate_socket(a.fileno())
        assert not os.get_inheritable(a.fileno())
        a.sendall(b"x")
        assert b.recv(1)==b"x"
    finally:
        a.close()
        b.close()


def test_pipe_and_unconnected_socket_refused():
    read,write=os.pipe()
    try:
        with pytest.raises(RuntimeError,match="Invalid remote descriptor"):
            validate_socket(write)
        os.fstat(write)
    finally:
        os.close(read)
        os.close(write)
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
        with pytest.raises(OSError):
            validate_socket(sock.fileno())
        os.fstat(sock.fileno())


def test_received_descriptors_closed_once():
    a,b=socket.socketpair()
    try:
        fd=a.detach()
        assert close_received([fd,fd])
        with pytest.raises(OSError):
            os.fstat(fd)
        b.settimeout(1)
        assert b.recv(1)==b""
    finally:
        a.close()
        b.close()
