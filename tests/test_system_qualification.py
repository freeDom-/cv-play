import socket
import time
import pytest
from cvplay.app_service import Handler
from cvplay.system_qualification import qualify_system
from test_app_service import running,request


@pytest.mark.parametrize("body",[False,True])
def test_absolute_request_deadline(tmp_path,monkeypatch,body):
    monkeypatch.setattr(Handler,"read_deadline",.4)
    with running(tmp_path) as server:
        with socket.create_connection(("127.0.0.1",server.server_port),timeout=3) as conn:
            if body:
                header=(f"POST /api/v1/diagnostics/capture HTTP/1.1\r\nHost: {server.host_header}\r\n"
                        f"Authorization: Bearer {server.token}\r\nOrigin: {server.origin}\r\n"
                        "Content-Type: application/json\r\nContent-Length: 100\r\n\r\n")
                conn.sendall(header.encode()+b"{")
            else:
                conn.sendall(b"GET /api/v1/status HTTP/1.1\r\nHost: ")
            started=time.monotonic()
            # Keep each write inside the inactivity timeout, but exceed the
            # fixed deadline. The server must disconnect without executing.
            disconnected=False
            while time.monotonic()-started<2:
                try:
                    conn.sendall(b" ")
                    conn.settimeout(.1)
                    if conn.recv(4096)==b"":
                        disconnected=True
                        break
                except socket.timeout:
                    continue
                except OSError:
                    disconnected=True
                    break
            assert disconnected
        assert request(server,"GET","/api/v1/status")[0]==200
        assert not server.app.jobs.list()


def test_ambiguous_request_headers(tmp_path):
    with running(tmp_path) as server:
        with socket.create_connection(("127.0.0.1",server.server_port),timeout=3) as conn:
            raw=(f"GET /api/v1/status HTTP/1.1\r\nHost: {server.host_header}\r\n"
                 f"Authorization: Bearer {server.token}\r\n"
                 "Content-Length: 0\r\nContent-Length: 4\r\n\r\n")
            conn.sendall(raw.encode())
            with conn.makefile("rb") as response:
                assert b" 400 " in response.readline()
        assert request(server,"GET","/api/v1/status",headers={"Expect":"100-continue"})[0]==417


def test_system_qualification_metrics():
    report=qualify_system(requests=3,frames=3)
    assert report["passed"] and not report["native_hardware_verified"]
    assert report["api_latency"]["samples"]==3
    assert 0<=report["api_latency"]["minimum_ms"]<=report["api_latency"]["p95_ms"]<=report["api_latency"]["maximum_ms"]
    assert report["capture"]["captures"]==3
    with pytest.raises(ValueError):
        qualify_system(requests=True)


def test_read_completion_rejects_elapsed_deadline_even_if_timer_is_late():
    import threading
    from unittest.mock import Mock
    handler=Handler.__new__(Handler)
    handler._read_lock=threading.Lock()
    handler._read_done=False
    handler._read_expired=False
    handler._read_until=time.monotonic()-1
    handler._read_timer=Mock()
    with pytest.raises(TimeoutError):
        handler._complete_read()
    assert not handler._read_done
    handler._read_timer.cancel.assert_not_called()
