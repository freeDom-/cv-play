import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from cvplay.integration import profile_health, stop_requested
from cvplay.models import OpenAIModel


def test_profile_health_read_only(tmp_path):
    from cvplay.storage import Profile
    Profile(tmp_path)
    (tmp_path / "sessions").mkdir()
    (tmp_path / "sessions" / "sample").write_bytes(b"abc")
    result = profile_health(tmp_path, 10**6)
    assert result["passed"] and result["databases"] == {"knowledge.sqlite3": True}
    assert not profile_health(tmp_path, 1)["passed"]
    (tmp_path / "bad.sqlite3").write_bytes(b"not a database")
    assert not profile_health(tmp_path, 10**6)["databases"]["bad.sqlite3"]


def test_stop_file(tmp_path):
    target = tmp_path / "stop"
    assert not stop_requested(target)
    target.touch()
    assert stop_requested(target)
    target.unlink()
    assert stop_requested(tmp_path / "missing" / "stop")


def test_actual_loopback_http_vision_protocol():
    # Real socket transport; independent test server decodes the transmitted PNG.
    # This is not a real multimodal model quality test.
    from io import BytesIO
    from base64 import b64decode
    from PIL import Image
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def respond(self, obj):
            data = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def do_GET(self):
            self.respond({"data": [{"id": "test"}]})
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            url = data["messages"][1]["content"][1]["image_url"]["url"]
            with Image.open(BytesIO(b64decode(url.split(",", 1)[1]))) as frame:
                color = {(255, 0, 0): "red", (0, 0, 255): "blue"}[frame.getpixel((0, 0))]
            self.respond({"choices": [{"message": {"content": json.dumps({"color": color})}}]})
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            model = OpenAIModel(f"http://127.0.0.1:{server.server_port}/v1", "test",
                                timeout=3, retries=0, deadline=5, max_calls=3)
            report = model.check()
            assert report["listed"] and report["vision_probe_passed"]
            assert report["requests"] == 3
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_empty_profile_fails(tmp_path):
    assert not profile_health(tmp_path, 1024)["passed"]


def test_health_cli_does_not_create_profile(tmp_path, capsys):
    import pytest
    from cvplay.cli import main
    with pytest.raises(SystemExit) as exc:
        main(["--profile", str(tmp_path), "profile-health"])
    assert exc.value.code == 1
    assert not list(tmp_path.iterdir())
    assert json.loads(capsys.readouterr().out)["passed"] is False


def test_wrong_schema_fails(tmp_path):
    with sqlite3.connect(tmp_path / "knowledge.sqlite3") as db:
        db.execute("CREATE TABLE sample (n INTEGER)")
    db.close()
    assert not profile_health(tmp_path, 10**6)["passed"]


def test_external_stop_latches(tmp_path):
    import pytest
    from cvplay.windows import WindowsGame
    game = WindowsGame.__new__(WindowsGame)
    game._closed = threading.Event()
    game._stopped = threading.Event()
    game._owner_thread = threading.get_ident()
    game._stop_file = tmp_path / "stop"
    game._stop_file.touch()
    with pytest.raises(InterruptedError, match="External stop"):
        game._check()
    game._stop_file.unlink()
    with pytest.raises(InterruptedError, match="stopped"):
        game._check()


def test_missing_profile_cli(tmp_path):
    import pytest
    from cvplay.cli import main
    path = tmp_path / "missing"
    with pytest.raises(SystemExit) as exc:
        main(["--profile", str(path), "profile-health"])
    assert exc.value.code == 2
    assert not path.exists()
